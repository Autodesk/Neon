#pragma once

/**
 * @file detail/checkpoint/core.h
 * @brief Grid-independent half of the checkpoint layer: manifest, topology files,
 *        directory / shard / barrier bookkeeping.
 *
 * Everything here is non-template and lives in @c src/checkpoint.cpp , so the
 * public @c CheckpointWriter / @c CheckpointReader templates in
 * @c <carbon/checkpoint.h> only carry the per-grid payload code.
 */

#include <carbon/export.h>
#include <carbon/system.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace carbon {

/**
 * File format of one checkpointed field's value array (the manifest is always JSON).
 *
 * - @c Bin : Dense / DenseDisg write the @c carbon::io native binary file; Block / Mgrid
 *   write a raw little-endian array of shape @c (blocks, MemZ, MemY, MemX, Components) .
 * - @c Npy : Block / Mgrid only. One NumPy array of that shape ( @c np.load reads it).
 * - @c Npz : Mgrid only. One NumPy array per stored level, named @c level_<l> .
 */
enum class CheckpointFormat {
  Bin,
  Npy,
  Npz,
};

namespace checkpoint_detail {

/** Manifest schema written by this build. Schema 1 (Dense-only, no @c grid object) is still read. */
inline constexpr std::uint32_t kSchemaVersion = 2U;
inline constexpr std::uint32_t kMinSchemaVersion = 1U;

enum class GridKind : int {
  Dense = 0,
  DenseDisg = 1,
  Block = 2,
  Mgrid = 3,
};

[[nodiscard]] CARBON_API auto
grid_kind_name(GridKind kind) noexcept -> const char*;

[[nodiscard]] CARBON_API auto
format_name(CheckpointFormat format) noexcept -> const char*;

/** Parse @c "bin" / @c "npy" / @c "npz" ; throws @c std::invalid_argument otherwise. */
[[nodiscard]] CARBON_API auto
format_from_name(std::string_view name) -> CheckpointFormat;

/**
 * Grid identity recorded in the manifest. @c brick / @c user_block / @c depth /
 * @c ref_factor are only meaningful for Block (depth 1) and Mgrid; @c blocks_per_level ,
 * @c topology_file and @c topology_id are filled at commit from the global topology.
 */
struct GridInfo {
  GridKind kind{GridKind::Dense};
  int64_t extent[3]{0, 0, 0};
  int depth{1};
  int ref_factor{1};
  int brick[3]{0, 0, 0};
  int user_block[3]{0, 0, 0};
  std::vector<std::uint64_t> blocks_per_level{};
  std::string topology_file{};
  std::uint64_t topology_id{0};
};

/**
 * Per-field manifest entry. Order in the manifest's @c fields array matches the
 * order @c CheckpointWriter::add was called.
 */
struct FieldEntry {
  std::string name;            ///< User-supplied symbolic name; primary key for @c load.
  std::string dtype;           ///< Native dtype tag (e.g. "f32", "i32").
  std::int32_t components{0};  ///< Components per cell.
  std::string file;            ///< Filename relative to the checkpoint directory.
  std::string format{"bin"};   ///< "bin", "npy" or "npz".
  int level{-1};               ///< Mgrid: stored level, or -1 for every level.
};

/**
 * In-memory mirror of @c manifest.json . @c global_extent duplicates @c grid.extent
 * (the finest extent for Mgrid) so schema-1 readers' key stays where it was.
 */
struct Manifest {
  std::uint32_t schema_version{kSchemaVersion};
  int64_t step{0};
  double time{0.0};
  int64_t global_extent[3]{0, 0, 0};
  int world_size{1};
  bool has_grid{false};  ///< False for schema 1 manifests (Dense implied).
  GridInfo grid{};
  std::vector<FieldEntry> fields{};
};

/**
 * Brick topology of one level: retained-brick origins (level-local voxel coordinates,
 * three @c int32 per brick) and activity masks ( @c word_count words per brick), sorted
 * by origin @c (z, y, x) .
 */
struct TopologyLevel {
  std::vector<std::int32_t> origins{};
  std::vector<std::uint32_t> masks{};

  [[nodiscard]] auto
  brick_count() const noexcept -> size_t {
    return origins.size() / 3U;
  }
};

/** Brick topology of a Block (one level) or Mgrid tower; one rank's shard or the whole grid. */
struct Topology {
  GridInfo grid{};
  std::uint32_t word_count{0};
  std::vector<TopologyLevel> levels{};
};

/** Sort every level's bricks by origin @c (z, y, x) , carrying the masks along. */
CARBON_API void
sort_topology(Topology& topology);

/**
 * FNV-1a 64 over the grid identity (kind, extent, depth, ref factor, brick and user-block
 * dims) and every level's sorted origins and masks. Independent of the GPU / rank layout
 * the topology was gathered from.
 */
[[nodiscard]] CARBON_API auto
topology_id(const Topology& topology) -> std::uint64_t;

/** Write @p topology to @p path (magic @c CARBTOPO ). */
CARBON_API void
write_topology_file(const std::string& path,
                    const Topology& topology);

/** Read one topology file written by @ref write_topology_file . */
[[nodiscard]] CARBON_API auto
read_topology_file(const std::string& path) -> Topology;

/**
 * Read the topology of the whole grid: the single file, or every @c .rank<N> shard
 * ( @c manifest.world_size of them) merged and sorted.
 */
[[nodiscard]] CARBON_API auto
read_global_topology(std::string_view dir,
                     const Manifest& manifest) -> Topology;

/**
 * O(1) activity lookup over a checkpoint's global topology: per level, a dense table from
 * candidate-brick index to mask slot. Backs the predicate handed to the @c Block /
 * @c MultiResBlock constructors on a rebuild, which call it once per voxel of every
 * candidate brick (and, on Mgrid, again for the z-cut weights).
 */
class CARBON_API BrickLattice {
public:
  explicit BrickLattice(const Topology& topology);

  /** Whether level-local voxel @c (x, y, z) of @p level is active in the checkpoint. */
  [[nodiscard]] auto
  is_active(int level,
            int64_t x,
            int64_t y,
            int64_t z) const noexcept -> bool;

private:
  struct Level {
    int64_t extent[3]{0, 0, 0};
    int64_t candidates[3]{0, 0, 0};
    std::vector<std::int32_t> slot{};
    std::vector<std::uint32_t> masks{};
  };
  int brick_[3]{0, 0, 0};
  std::uint32_t word_count_{0};
  std::vector<Level> levels_{};
};

/**
 * Everything a grid rebuild needs: the manifest plus a lattice over the merged, id-checked
 * global topology. Throws @c std::invalid_argument when the checkpoint is not of @p kind ,
 * its brick / user-block dims differ from @p brick / @p user_block , or its world size
 * differs from @p system 's; @c std::runtime_error when the topology does not hash to the
 * manifest's id.
 */
struct RebuildSpec {
  Manifest manifest{};
  std::shared_ptr<const BrickLattice> lattice{};
};

[[nodiscard]] CARBON_API auto
load_rebuild_spec(std::string_view dir,
                  const System& system,
                  GridKind kind,
                  const int (&brick)[3],
                  const int (&user_block)[3]) -> RebuildSpec;

/** MPI world rank of @p system , 0 when not distributed. */
[[nodiscard]] CARBON_API auto
world_rank(const System& system) -> int;

/** MPI world size of @p system , 1 when not distributed. */
[[nodiscard]] CARBON_API auto
world_size(const System& system) -> int;

/** Collective barrier when @p system is distributed; no-op otherwise. */
CARBON_API void
barrier(const System& system);

/**
 * Build the per-field shard path. Single-process returns @c <dir>/<file> ; MPI returns
 * @c <dir>/<file>.rank<world_rank> .
 */
[[nodiscard]] CARBON_API auto
field_shard_path(std::string_view dir,
                 std::string_view file,
                 const System& system) -> std::string;

/** Create the checkpoint directory if missing; rank 0 only under MPI; barrier-synced. */
CARBON_API void
ensure_directory(std::string_view dir,
                 const System& system);

/** Serialise @p manifest to @c <dir>/manifest.json . Caller is responsible for rank gating. */
CARBON_API void
write_manifest(std::string_view dir,
               const Manifest& manifest);

/** Parse @c <dir>/manifest.json . Throws on malformed JSON or an unknown schema. */
[[nodiscard]] CARBON_API auto
read_manifest(std::string_view dir) -> Manifest;

/**
 * Validate a manifest against the grid the reader is bound to: schema, grid kind
 * (Dense and DenseDisg are interchangeable), extent, brick / depth / ref factor, and
 * world size when either side is distributed.
 */
CARBON_API void
validate_manifest(const Manifest& manifest,
                  const GridInfo& grid,
                  const System& system);

/** Look up @p name in @p manifest ; throws @c std::out_of_range listing the present names. */
[[nodiscard]] CARBON_API auto
find_field(const Manifest& manifest,
           std::string_view name) -> const FieldEntry&;

/** Reject empty names, path separators, @c . / @c .. and reserved names. */
CARBON_API void
require_safe_field_name(std::string_view name);

/**
 * Directory, shard, topology and commit bookkeeping shared by every
 * @c CheckpointWriter<Grid> instantiation.
 */
class CARBON_API WriterCore {
public:
  WriterCore(std::string_view dir,
             System system,
             GridInfo grid,
             int64_t step,
             double time);

  ~WriterCore();

  WriterCore(const WriterCore&) = delete;
  WriterCore&
  operator=(const WriterCore&) = delete;
  WriterCore(WriterCore&&) = delete;
  WriterCore&
  operator=(WriterCore&&) = delete;

  [[nodiscard]] auto
  dir() const noexcept -> const std::string& {
    return dir_;
  }

  [[nodiscard]] auto
  system() const noexcept -> const System& {
    return system_;
  }

  [[nodiscard]] auto
  grid() const noexcept -> const GridInfo& {
    return grid_;
  }

  /** This rank's on-disk path for @p file inside the checkpoint directory. */
  [[nodiscard]] auto
  path_for(std::string_view file) const -> std::string;

  /** Validate @p name and reject a name already added. */
  void
  check_new_field(std::string_view name) const;

  void
  add_entry(FieldEntry entry);

  /** Write this rank's topology shard; the global id is computed at @ref commit . */
  void
  write_topology(const Topology& local);

  /** Barrier, rank 0 writes @c manifest.json , barrier. Idempotent. */
  void
  commit();

  [[nodiscard]] auto
  entries() const noexcept -> const std::vector<FieldEntry>& {
    return entries_;
  }

private:
  std::string dir_;
  System system_;
  GridInfo grid_;
  int64_t step_{0};
  double time_{0.0};
  bool committed_{false};
  std::vector<FieldEntry> entries_{};
};

/** Manifest parsing, validation and topology verification shared by @c CheckpointReader<Grid> . */
class CARBON_API ReaderCore {
public:
  ReaderCore(std::string_view dir,
             System system,
             const GridInfo& grid);

  [[nodiscard]] auto
  dir() const noexcept -> const std::string& {
    return dir_;
  }

  [[nodiscard]] auto
  system() const noexcept -> const System& {
    return system_;
  }

  [[nodiscard]] auto
  manifest() const noexcept -> const Manifest& {
    return manifest_;
  }

  [[nodiscard]] auto
  path_for(std::string_view file) const -> std::string;

  /**
   * Throw @c std::invalid_argument unless @p local (this rank's bricks, sorted) equals
   * the checkpoint's topology for this rank: the whole grid single-process, this rank's
   * shard under MPI.
   */
  void
  verify_local_topology(const Topology& local) const;

private:
  std::string dir_;
  System system_;
  Manifest manifest_{};
};

}  // namespace checkpoint_detail

}  // namespace carbon
