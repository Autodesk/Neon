#pragma once

/**
 * @file checkpoint.h
 * @brief Named-checkpoint writer / reader for every carbon grid: @c Dense , @c DenseDisg ,
 *        @c Block and @c MultiResBlock (Mgrid).
 *
 * A checkpoint is a single directory holding a JSON manifest plus one file per field (and,
 * for the brick grids, a topology file). The directory's name is the checkpoint identity
 * (the user supplies it); the manifest carries the step / sim-time metadata, the grid's
 * identity, and the list of fields with their dtype + components + format + on-disk filename.
 *
 * @par Disk layout
 * @code
 *   <dir>/
 *     manifest.json             // rank-0 only; presence == commit marker
 *     topology.bin              // Block / Mgrid: sorted brick origins + activity masks
 *     <field_name>.bin          // Dense / DenseDisg: carbon::io native file;
 *                               // Block / Mgrid: raw (blocks, MemZ, MemY, MemX, C) array
 *     <field_name>.npy          // Block / Mgrid: the same array as a NumPy .npy
 *     <field_name>.npz          // Mgrid: one "level_<l>" array per stored level
 *     <file>.rank<N>            // under MPI: one shard per rank of each file above
 * @endcode
 *
 * @par Layout independence
 * Block / Mgrid bricks are written in global origin order @c (z, y, x) per level, and the
 * Dense / DenseDisg native payload is component-major then global z order, so a
 * single-process checkpoint loads on any GPU count. Under MPI each rank writes and reads its
 * own shard, so the world size must match.
 *
 * @par Grid rebuild
 * @ref checkpoint::load_block and @ref checkpoint::load_mgrid rebuild a brick grid from the
 * topology alone (every rank reads every topology shard, since the constructors query
 * activity outside the rank's own slab). The rebuilt grid has the original bricks and masks.
 *
 * @par Atomic commit (writer)
 * Under MPI the writer ctor barrier-syncs the @c mkdir on rank 0 before any rank starts
 * writing shards, every @c add() runs on every rank in lock-step, and @c commit() emits the
 * @c manifest.json from rank 0 only, fenced by two barriers (one before so all shards are
 * visible, one after so subsequent reader ctors on every rank see the manifest).
 *
 * @par Sync from / to device
 * The default surface is explicit (matches @ref io::write_native ): the caller downloads /
 * uploads device data with @c carbon::Transfer<T> and the checkpoint layer only touches
 * @c cpu_buffers . Opt in to layer-side device-host sync with
 * @ref CheckpointWriter::sync_from_device or @ref CheckpointReader::sync_to_device .
 * Only owned cells / bricks are stored; halos and ghost bricks are refreshed by the next
 * halo update.
 *
 * @par Out of scope today
 * Multi-checkpoint discovery ( @c list / @c latest ), compression, async I/O, and
 * restoring an MPI checkpoint on a different number of ranks.
 */

#include <carbon/block.h>
#include <carbon/dense.h>
#include <carbon/dense_disg.h>
#include <carbon/detail/checkpoint/brick.h>
#include <carbon/detail/checkpoint/core.h>
#include <carbon/export.h>
#include <carbon/io.h>
#include <carbon/logging.h>
#include <carbon/mgrid.h>
#include <carbon/system.h>
#include <carbon/transfer.h>

#include <cstdint>
#include <fstream>
#include <ios>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace carbon {

namespace checkpoint_detail {

template <typename Grid>
inline constexpr bool kIsCartesianGrid =
    std::is_same_v<Grid, ::carbon::Dense> || std::is_same_v<Grid, ::carbon::DenseDisg>;

template <typename Grid>
struct IsBrickGrid : std::false_type {};

template <typename SBlock>
struct IsBrickGrid<::carbon::Block<SBlock>> : std::true_type {};

template <typename SBlock>
struct IsBrickGrid<::carbon::MultiResBlock<SBlock>> : std::true_type {};

template <typename Grid>
inline constexpr bool kIsBrickGrid = IsBrickGrid<Grid>::value;

template <typename Grid>
struct IsMgrid : std::false_type {};

template <typename SBlock>
struct IsMgrid<::carbon::MultiResBlock<SBlock>> : std::true_type {};

template <typename Grid>
inline constexpr bool kIsMgrid = IsMgrid<Grid>::value;

[[nodiscard]] inline auto
grid_info(const ::carbon::Dense& dense) -> GridInfo {
  GridInfo info;
  info.kind = GridKind::Dense;
  const auto e = dense.global_extent();
  info.extent[0] = e.x;
  info.extent[1] = e.y;
  info.extent[2] = e.z;
  return info;
}

[[nodiscard]] inline auto
grid_info(const ::carbon::DenseDisg& dense_disg) -> GridInfo {
  GridInfo info;
  info.kind = GridKind::DenseDisg;
  const auto e = dense_disg.global_extent();
  info.extent[0] = e.x;
  info.extent[1] = e.y;
  info.extent[2] = e.z;
  return info;
}

/** Copy every per-GPU buffer of @p src into @p dst and wait; no-op when either is empty. */
template <typename T>
void
sync_buffers(const System& system,
             const Buffer<T>& src,
             const Buffer<T>& dst) {
  if (src.empty() || dst.empty()) {
    return;
  }
  // System is a shared-state handle (cheap copy); stream() is non-const.
  System sys = system;
  const Stream stream = sys.stream();
  Transfer<T>(sys, src, dst)(stream);
  stream.wait();
}

/** Duck-typed field view over explicit host buffers, for the io.h payload helpers. */
template <typename T, int C>
struct HostView {
  using value_type = T;
  static constexpr int components = C;
  Buffer<T>* buffers;

  [[nodiscard]] auto
  cpu_buffers() const noexcept -> Buffer<T>& {
    return *buffers;
  }
};

}  // namespace checkpoint_detail

/**
 * @brief Write a named checkpoint of one or more fields of one grid.
 *
 * Construct, call @ref add for every field to persist (each may have its own @c T and
 * @c Components ), then call @ref commit to seal the checkpoint. Without @ref commit the
 * checkpoint is treated as in-flight by readers (the @c manifest.json marker is not
 * written) and the destructor logs a warning. The grid type is deduced:
 * @code
 *   carbon::CheckpointWriter w(dir, dense, step, time);   // CheckpointWriter<Dense>
 *   w.add("rho", rho).commit();
 * @endcode
 *
 * @par Lifetime / threading
 * Single-shot: build, add, commit. Not thread-safe. The grid is captured by reference and
 * must outlive the writer.
 */
template <typename Grid>
class CheckpointWriter {
  static_assert(checkpoint_detail::kIsCartesianGrid<Grid> || checkpoint_detail::kIsBrickGrid<Grid>,
                "CheckpointWriter: Grid must be Dense, DenseDisg, Block or MultiResBlock");

public:
  /**
   * @param dir   Checkpoint directory. Created if absent (rank 0 under MPI).
   * @param grid  Grid the fields live on. Captured by const-reference.
   * @param step  User-meaningful step / iteration index, surfaced by @ref CheckpointReader::step .
   * @param time  User-meaningful sim-time, surfaced by @ref CheckpointReader::time .
   *
   * Block / Mgrid write the topology file here.
   */
  CheckpointWriter(std::string_view dir,
                   const Grid& grid,
                   int64_t step = 0,
                   double time = 0.0)
      : grid_(grid),
        core_(dir,
              grid.system(),
              checkpoint_detail::grid_info(grid),
              step,
              time) {
    if constexpr (checkpoint_detail::kIsBrickGrid<Grid>) {
      core_.write_topology(checkpoint_detail::local_topology<typename Grid::BlockPolicy>(
          core_.grid(), checkpoint_detail::level_grids(grid_)));
    }
  }

  CheckpointWriter(const CheckpointWriter&) = delete;
  CheckpointWriter&
  operator=(const CheckpointWriter&) = delete;
  CheckpointWriter(CheckpointWriter&&) = delete;
  CheckpointWriter&
  operator=(CheckpointWriter&&) = delete;
  ~CheckpointWriter() = default;

  /**
   * @brief Persist @p field 's owned cells under the symbolic name @p name .
   *
   * @param format Dense / DenseDisg: only @c Bin (the native file). Block: @c Bin or @c Npy .
   *               Mgrid: @c Bin , @c Npy or @c Npz .
   * @param level  Mgrid only: store just this level ( @c -1 , the default, stores all).
   *
   * The host mirror ( @c field.cpu_buffers ) must be populated unless @ref sync_from_device
   * was set, in which case the writer issues a @c Transfer<T> device->host first.
   *
   * @throws std::invalid_argument when @p name is unsafe as a path component or already
   *         added, the field has no host mirror, or @p format / @p level is not valid for
   *         this grid type.
   * @throws std::runtime_error    on filesystem errors during the per-shard write.
   */
  template <typename FieldT>
  auto
  add(std::string_view name,
      const FieldT& field,
      CheckpointFormat format = CheckpointFormat::Bin,
      int level = -1) -> CheckpointWriter& {
    using T = typename FieldT::value_type;
    constexpr int C = FieldT::components;
    static_assert(std::is_same_v<FieldT, typename Grid::template Field<T, C>>,
                  "CheckpointWriter::add: the field does not belong to this grid type");
    if constexpr (checkpoint_detail::kIsMgrid<Grid>) {
      std::vector<const Buffer<T>*> hosts;
      for (int l = 0; l < grid_.depth(); ++l) {
        const auto& lf = field.level_field(l);
        if (sync_from_device_ && (level == -1 || level == l)) {
          checkpoint_detail::sync_buffers(core_.system(), lf.gpu_buffers(), lf.cpu_buffers());
        }
        hosts.push_back(&lf.cpu_buffers());
      }
      return add_host<T, C>(name, hosts, format, level);
    } else {
      if (sync_from_device_) {
        checkpoint_detail::sync_buffers(core_.system(), field.gpu_buffers(), field.cpu_buffers());
      }
      return add_host<T, C>(name, {&field.cpu_buffers()}, format, level);
    }
  }

  /**
   * @brief As @ref add , but from explicit per-level host buffers (one entry per grid level,
   *        each holding one buffer per local GPU in the field's own layout).
   *
   * For callers that stage device data themselves (the Python bindings).
   */
  template <typename T,
            int C>
  auto
  add_host(std::string_view name,
           const std::vector<const Buffer<T>*>& hosts,
           CheckpointFormat format = CheckpointFormat::Bin,
           int level = -1) -> CheckpointWriter& {
    if constexpr (checkpoint_detail::kIsCartesianGrid<Grid>) {
      if (format != CheckpointFormat::Bin || level != -1) {
        log::throw_with_log<std::invalid_argument>(
            "CheckpointWriter::add: field '{}': Dense / DenseDisg fields are stored as the "
            "native bin file; npy, npz and level are Block / Mgrid options",
            name);
      }
      core_.check_new_field(name);
      add_native_<T, C>(name, *hosts.at(0));
    } else {
      checkpoint_detail::write_brick_field<T, C, typename Grid::BlockPolicy>(
          core_, name, checkpoint_detail::level_grids(grid_), hosts, format, level);
    }
    return *this;
  }

  /**
   * @brief Opt in to layer-side device->host sync inside @ref add .
   *
   * Off by default to match @ref io::write_native semantics. When on, every subsequent
   * @ref add issues a @c Transfer<T> from @c gpu_buffers to @c cpu_buffers and waits
   * before reading the host mirror.
   */
  auto
  sync_from_device(bool yes) noexcept -> CheckpointWriter& {
    sync_from_device_ = yes;
    return *this;
  }

  /**
   * @brief Seal the checkpoint by emitting @c <dir>/manifest.json .
   *
   * Under MPI the call collectively barriers, rank 0 writes the manifest, and a second
   * barrier ensures every rank's subsequent @ref CheckpointReader sees the commit.
   * Idempotent: subsequent @ref commit calls are no-ops.
   */
  void
  commit() {
    core_.commit();
  }

private:
  template <typename T,
            int C>
  void
  add_native_(std::string_view name,
              const Buffer<T>& host) {
    const std::string file = std::string(name) + ".bin";
    const std::string path = core_.path_for(file);
    std::ofstream out(path, std::ios::binary);
    if (!out) {
      log::throw_with_log<std::runtime_error>(
          "CheckpointWriter::add: failed to open '{}' for writing", path);
    }
    const char* dtype_tag = ::carbon::io::detail::native_dtype_tag<T>();
    ::carbon::io::detail::write_native_header(
        out, ::carbon::io::detail::make_native_header(grid_, /*num_fields=*/1U));
    ::carbon::io::detail::write_native_field_meta(out, name, dtype_tag, C);
    const checkpoint_detail::HostView<T, C> view{const_cast<Buffer<T>*>(&host)};
    ::carbon::io::detail::write_native_field_payload(out, grid_, view);
    if (!out.good()) {
      log::throw_with_log<std::runtime_error>("CheckpointWriter::add: write to '{}' failed", path);
    }

    checkpoint_detail::FieldEntry entry;
    entry.name = std::string(name);
    entry.dtype = std::string(dtype_tag);
    entry.components = C;
    entry.file = file;
    entry.format = format_name(CheckpointFormat::Bin);
    core_.add_entry(std::move(entry));
  }

  [[nodiscard]] static auto
  format_name(CheckpointFormat format) noexcept -> const char* {
    return checkpoint_detail::format_name(format);
  }

  const Grid& grid_;
  checkpoint_detail::WriterCore core_;
  bool sync_from_device_{false};
};

/**
 * @brief Read a named checkpoint produced by @ref CheckpointWriter .
 *
 * The constructor loads @c <dir>/manifest.json and validates it against the bound grid:
 * schema, grid kind (Dense and DenseDisg are interchangeable), extent, world size, and for
 * Block / Mgrid the brick layout and the exact brick topology. @ref load looks up a field by
 * name and populates the bound field's host mirror; with @ref sync_to_device on, the host
 * mirror is pushed back to device on every load.
 */
template <typename Grid>
class CheckpointReader {
  static_assert(checkpoint_detail::kIsCartesianGrid<Grid> || checkpoint_detail::kIsBrickGrid<Grid>,
                "CheckpointReader: Grid must be Dense, DenseDisg, Block or MultiResBlock");

public:
  /**
   * @throws std::runtime_error    on malformed JSON or missing manifest.
   * @throws std::invalid_argument on schema / grid / extent / topology mismatch.
   */
  CheckpointReader(std::string_view dir,
                   const Grid& grid)
      : grid_(grid),
        core_(dir,
              grid.system(),
              checkpoint_detail::grid_info(grid)) {
    if constexpr (checkpoint_detail::kIsBrickGrid<Grid>) {
      core_.verify_local_topology(checkpoint_detail::local_topology<typename Grid::BlockPolicy>(
          checkpoint_detail::grid_info(grid_), checkpoint_detail::level_grids(grid_)));
    }
  }

  CheckpointReader(const CheckpointReader&) = delete;
  CheckpointReader&
  operator=(const CheckpointReader&) = delete;
  CheckpointReader(CheckpointReader&&) = delete;
  CheckpointReader&
  operator=(CheckpointReader&&) = delete;
  ~CheckpointReader() = default;

  /** User-supplied @c step from the writer's ctor. */
  [[nodiscard]] auto
  step() const noexcept -> int64_t {
    return core_.manifest().step;
  }

  /** User-supplied @c time from the writer's ctor. */
  [[nodiscard]] auto
  time() const noexcept -> double {
    return core_.manifest().time;
  }

  /** Brick topology id (FNV-1a 64) of a Block / Mgrid checkpoint; 0 for Dense / DenseDisg. */
  [[nodiscard]] auto
  topology_id() const noexcept -> std::uint64_t {
    return core_.manifest().grid.topology_id;
  }

  /** Names of every field in the checkpoint, in the order @ref CheckpointWriter::add was called. */
  [[nodiscard]] auto
  field_names() const -> std::vector<std::string> {
    std::vector<std::string> names;
    names.reserve(core_.manifest().fields.size());
    for (const auto& e : core_.manifest().fields) {
      names.push_back(e.name);
    }
    return names;
  }

  /** Manifest entry of @p name (dtype, components, format, level). */
  [[nodiscard]] auto
  field_entry(std::string_view name) const -> const checkpoint_detail::FieldEntry& {
    return checkpoint_detail::find_field(core_.manifest(), name);
  }

  /**
   * @brief Load the field stored under @p name into @p field .
   *
   * Validates the on-disk dtype + component count against @p field 's template parameters
   * before reading. @p default_value fills every Mgrid level a single-level checkpoint does
   * not store, and is then required.
   *
   * @throws std::out_of_range     when @p name is not present in the manifest.
   * @throws std::invalid_argument on dtype / component / header / shape mismatch, or a
   *         single-level field loaded without @p default_value .
   * @throws std::runtime_error    on filesystem errors or a truncated / corrupt file.
   */
  template <typename FieldT>
  void
  load(std::string_view name,
       FieldT& field,
       std::optional<typename FieldT::value_type> default_value = std::nullopt) {
    using T = typename FieldT::value_type;
    constexpr int C = FieldT::components;
    static_assert(std::is_same_v<FieldT, typename Grid::template Field<T, C>>,
                  "CheckpointReader::load: the field does not belong to this grid type");
    if constexpr (checkpoint_detail::kIsMgrid<Grid>) {
      std::vector<Buffer<T>*> hosts;
      for (int l = 0; l < grid_.depth(); ++l) {
        hosts.push_back(&field.level_field(l).cpu_buffers());
      }
      load_host<T, C>(name, hosts, default_value);
      if (sync_to_device_) {
        for (int l = 0; l < grid_.depth(); ++l) {
          auto& lf = field.level_field(l);
          checkpoint_detail::sync_buffers(core_.system(), lf.cpu_buffers(), lf.gpu_buffers());
        }
      }
    } else {
      load_host<T, C>(name, {&field.cpu_buffers()}, default_value);
      if (sync_to_device_) {
        checkpoint_detail::sync_buffers(core_.system(), field.cpu_buffers(), field.gpu_buffers());
      }
    }
  }

  /** As @ref load , into explicit per-level host buffers (see @ref CheckpointWriter::add_host ). */
  template <typename T,
            int C>
  void
  load_host(std::string_view name,
            const std::vector<Buffer<T>*>& hosts,
            std::optional<T> default_value = std::nullopt) {
    if constexpr (checkpoint_detail::kIsCartesianGrid<Grid>) {
      load_native_<T, C>(name, *hosts.at(0));
    } else {
      checkpoint_detail::read_brick_field<T, C, typename Grid::BlockPolicy>(
          core_, name, checkpoint_detail::level_grids(grid_), hosts, default_value);
    }
  }

  /**
   * @brief Opt in to layer-side host->device sync inside @ref load .
   *
   * Off by default to match @ref io::read_native semantics.
   */
  auto
  sync_to_device(bool yes) noexcept -> CheckpointReader& {
    sync_to_device_ = yes;
    return *this;
  }

private:
  template <typename T,
            int C>
  void
  load_native_(std::string_view name,
               Buffer<T>& host) {
    const auto& entry = checkpoint_detail::find_field(core_.manifest(), name);
    checkpoint_detail::require_entry_type<T, C>(entry);
    const char* expected_tag = ::carbon::io::detail::native_dtype_tag<T>();

    const std::string path = core_.path_for(entry.file);
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      log::throw_with_log<std::runtime_error>(
          "CheckpointReader::load: failed to open '{}' for reading", path);
    }

    const auto hdr = ::carbon::io::detail::read_native_header(in);
    ::carbon::io::detail::validate_native_header_relayout(hdr, grid_);
    if (hdr.num_fields != 1U) {
      log::throw_with_log<std::invalid_argument>(
          "CheckpointReader::load: '{}' has num_fields={}, expected 1", path, hdr.num_fields);
    }
    const auto meta = ::carbon::io::detail::read_native_field_meta(in);
    if (std::string_view(meta.dtype) != expected_tag) {
      log::throw_with_log<std::invalid_argument>(
          "CheckpointReader::load: '{}' field meta dtype '{}' does not match bound Field's dtype "
          "'{}'",
          path, meta.dtype, expected_tag);
    }
    if (meta.components != C) {
      log::throw_with_log<std::invalid_argument>(
          "CheckpointReader::load: '{}' field meta components {} does not match bound Field's "
          "Components {}",
          path, meta.components, C);
    }
    checkpoint_detail::HostView<T, C> view{&host};
    ::carbon::io::detail::read_native_field_payload(in, grid_, view);
  }

  const Grid& grid_;
  checkpoint_detail::ReaderCore core_;
  bool sync_to_device_{false};
};

namespace checkpoint {

/**
 * @brief Rebuild the @c Block a checkpoint in @p dir was written from.
 *
 * Reads the topology (every rank reads every shard), checks it against the manifest's
 * topology id and @p SBlock 's brick dims, and constructs the grid with the original bricks
 * and activity masks on @p system 's GPUs (any count single-process).
 *
 * @throws std::invalid_argument when the checkpoint is not a Block checkpoint, its brick
 *         differs from @p SBlock , or its world size differs from @p system 's.
 * @throws std::runtime_error    on a missing / corrupt manifest or topology.
 */
template <typename SBlock = detail::block::DefaultStaticBlock>
[[nodiscard]] auto
load_block(System system,
           std::string_view dir,
           std::string name = {}) -> Block<SBlock> {
  checkpoint_detail::GridInfo dims;
  checkpoint_detail::set_brick_dims<SBlock>(dims);
  const auto spec = checkpoint_detail::load_rebuild_spec(
      dir, system, checkpoint_detail::GridKind::Block, dims.brick, dims.user_block);
  const auto lattice = spec.lattice;
  const auto& e = spec.manifest.grid.extent;
  return Block<SBlock>(
      std::move(system), int64_3d{e[0], e[1], e[2]},
      [lattice](const int64_3d& v) -> bool {
        return lattice->is_active(0, v.x, v.y, v.z);
      },
      std::move(name));
}

/**
 * @brief Rebuild the @c MultiResBlock a checkpoint in @p dir was written from.
 *
 * As @ref load_block , per level. Moving to more GPUs must still satisfy the multi-slab
 * z-alignment rule of @c MultiResBlock 's constructor.
 */
template <typename SBlock = DefaultMultiResBlock>
[[nodiscard]] auto
load_mgrid(System system,
           std::string_view dir,
           std::string name = {}) -> MultiResBlock<SBlock> {
  checkpoint_detail::GridInfo dims;
  checkpoint_detail::set_brick_dims<SBlock>(dims);
  const auto spec = checkpoint_detail::load_rebuild_spec(
      dir, system, checkpoint_detail::GridKind::Mgrid, dims.brick, dims.user_block);
  const auto lattice = spec.lattice;
  const auto& g = spec.manifest.grid;
  return MultiResBlock<SBlock>(
      std::move(system), int64_3d{g.extent[0], g.extent[1], g.extent[2]}, g.depth,
      [lattice](int level, const int64_3d& v) -> bool {
        return lattice->is_active(level, v.x, v.y, v.z);
      },
      g.ref_factor, std::move(name));
}

}  // namespace checkpoint

}  // namespace carbon
