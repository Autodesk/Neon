#pragma once

/**
 * @file detail/checkpoint/brick.h
 * @brief Block / Mgrid half of the checkpoint layer: canonical brick order, topology
 *        gathering, and the streamed @c (block, z, y, x, c) payload in bin / npy / npz.
 *
 * Bricks are written in global origin order @c (z, y, x) per level, gathered across the
 * local GPUs, so a single-process checkpoint does not depend on the GPU count it was
 * written with. Under MPI each rank writes its own bricks in that order.
 */

#include <carbon/block.h>
#include <carbon/detail/checkpoint/core.h>
#include <carbon/detail/checkpoint/npy.h>
#include <carbon/io.h>
#include <carbon/logging.h>
#include <carbon/mgrid.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace carbon::checkpoint_detail {

/** One owned brick: the local GPU it lives on and its local block index there. */
struct BrickRef {
  std::uint32_t gpu;
  std::uint32_t block;
};

/** Every owned brick of @p grid on this rank, sorted by origin @c (z, y, x) . */
template <typename SBlock>
[[nodiscard]] auto
canonical_bricks(const Block<SBlock>& grid) -> std::vector<BrickRef> {
  std::vector<BrickRef> refs;
  refs.reserve(grid.block_count());
  for (size_t g = 0; g < grid.gpu_count(); ++g) {
    const uint32_t n = grid.block_count(g);
    for (uint32_t b = 0; b < n; ++b) {
      refs.push_back(BrickRef{static_cast<std::uint32_t>(g), b});
    }
  }
  const auto key = [&grid](const BrickRef& r) {
    const int32_3d o = grid.host_origins(r.gpu)[r.block];
    return std::make_tuple(o.z, o.y, o.x);
  };
  std::sort(refs.begin(), refs.end(), [&](const BrickRef& a, const BrickRef& b) {
    return key(a) < key(b);
  });
  return refs;
}

template <typename SBlock>
void
set_brick_dims(GridInfo& info) noexcept {
  info.brick[0] = SBlock::MemX;
  info.brick[1] = SBlock::MemY;
  info.brick[2] = SBlock::MemZ;
  info.user_block[0] = SBlock::UserX;
  info.user_block[1] = SBlock::UserY;
  info.user_block[2] = SBlock::UserZ;
}

template <typename SBlock>
[[nodiscard]] auto
grid_info(const Block<SBlock>& grid) -> GridInfo {
  GridInfo info;
  info.kind = GridKind::Block;
  const auto& e = grid.domain_extent();
  info.extent[0] = e.x;
  info.extent[1] = e.y;
  info.extent[2] = e.z;
  info.depth = 1;
  info.ref_factor = 1;
  set_brick_dims<SBlock>(info);
  return info;
}

template <typename SBlock>
[[nodiscard]] auto
grid_info(const MultiResBlock<SBlock>& grid) -> GridInfo {
  GridInfo info;
  info.kind = GridKind::Mgrid;
  const auto& e = grid.finest_extent();
  info.extent[0] = e.x;
  info.extent[1] = e.y;
  info.extent[2] = e.z;
  info.depth = grid.depth();
  info.ref_factor = grid.ref_factor();
  set_brick_dims<SBlock>(info);
  return info;
}

template <typename SBlock>
[[nodiscard]] auto
topology_level(const Block<SBlock>& grid,
               const std::vector<BrickRef>& order) -> TopologyLevel {
  constexpr int kWords = SBlock::WordCount;
  TopologyLevel level;
  level.origins.reserve(3U * order.size());
  level.masks.reserve(static_cast<size_t>(kWords) * order.size());
  for (const BrickRef& r : order) {
    const int32_3d o = grid.host_origins(r.gpu)[r.block];
    level.origins.insert(level.origins.end(), {o.x, o.y, o.z});
    const auto& mask = grid.host_bitmasks(r.gpu)[r.block];
    level.masks.insert(level.masks.end(), mask.words, mask.words + kWords);
  }
  return level;
}

/** This rank's topology of a list of levels (one for Block, the tower for Mgrid). */
template <typename SBlock>
[[nodiscard]] auto
local_topology(const GridInfo& info,
               const std::vector<const Block<SBlock>*>& levels) -> Topology {
  Topology t;
  t.grid = info;
  t.word_count = static_cast<std::uint32_t>(SBlock::WordCount);
  for (const auto* level : levels) {
    t.levels.push_back(topology_level(*level, canonical_bricks(*level)));
  }
  return t;
}

template <typename SBlock>
[[nodiscard]] auto
level_grids(const Block<SBlock>& grid) -> std::vector<const Block<SBlock>*> {
  return {&grid};
}

template <typename SBlock>
[[nodiscard]] auto
level_grids(const MultiResBlock<SBlock>& grid) -> std::vector<const Block<SBlock>*> {
  std::vector<const Block<SBlock>*> levels;
  for (int l = 0; l < grid.depth(); ++l) {
    levels.push_back(&grid.grid(l));
  }
  return levels;
}

/** Bytes of one brick of a @c (T, C) field. */
template <typename T, int C, typename SBlock>
inline constexpr size_t kBrickBytes = sizeof(T) * static_cast<size_t>(C) * SBlock::VoxelCount;

template <typename T,
          int C,
          typename SBlock>
void
require_host_buffers(const Block<SBlock>& grid,
                     const Buffer<T>& host,
                     const char* what) {
  if (host.size() != grid.gpu_count()) {
    log::throw_with_log<std::invalid_argument>(
        "{}: field has {} host buffer(s) for a grid on {} GPU(s); construct it with "
        "MemorySide::Host or HostDevice, or enable device sync",
        what, host.size(), grid.gpu_count());
  }
  for (size_t g = 0; g < grid.gpu_count(); ++g) {
    const size_t need = static_cast<size_t>(grid.block_count(g)) * C * SBlock::VoxelCount;
    if (host[g].size() < need) {
      log::throw_with_log<std::invalid_argument>(
          "{}: host buffer {} holds {} elements, the grid's owned bricks need {}", what, g,
          host[g].size(), need);
    }
  }
}

/**
 * Stream the owned bricks of one level in @p order , each transposed from the field's
 * @c [C][MemZ][MemY][MemX] SoA brick to @c [MemZ][MemY][MemX][C] .
 */
template <typename T,
          int C,
          typename SBlock,
          typename Sink>
void
write_level_payload(const std::vector<BrickRef>& order,
                    const Buffer<T>& host,
                    Sink&& sink) {
  constexpr int kVoxels = SBlock::VoxelCount;
  std::vector<T> scratch(static_cast<size_t>(kVoxels) * C);
  for (const BrickRef& r : order) {
    const T* src = host[r.gpu].data() + static_cast<size_t>(r.block) * C * kVoxels;
    for (int v = 0; v < kVoxels; ++v) {
      for (int c = 0; c < C; ++c) {
        scratch[static_cast<size_t>(v) * C + c] = src[static_cast<size_t>(c) * kVoxels + v];
      }
    }
    sink(scratch.data(), scratch.size() * sizeof(T));
  }
}

/** Inverse of @ref write_level_payload . @p source must throw on a short read. */
template <typename T,
          int C,
          typename SBlock,
          typename Source>
void
read_level_payload(const std::vector<BrickRef>& order,
                   Buffer<T>& host,
                   Source&& source) {
  constexpr int kVoxels = SBlock::VoxelCount;
  std::vector<T> scratch(static_cast<size_t>(kVoxels) * C);
  for (const BrickRef& r : order) {
    source(scratch.data(), scratch.size() * sizeof(T));
    T* dst = host[r.gpu].data() + static_cast<size_t>(r.block) * C * kVoxels;
    for (int v = 0; v < kVoxels; ++v) {
      for (int c = 0; c < C; ++c) {
        dst[static_cast<size_t>(c) * kVoxels + v] = scratch[static_cast<size_t>(v) * C + c];
      }
    }
  }
}

template <typename T,
          int C,
          typename SBlock>
void
fill_level(const Block<SBlock>& grid,
           Buffer<T>& host,
           T value) {
  for (size_t g = 0; g < grid.gpu_count(); ++g) {
    const size_t n = static_cast<size_t>(grid.block_count(g)) * C * SBlock::VoxelCount;
    std::fill(host[g].data(), host[g].data() + n, value);
  }
}

template <typename SBlock,
          int C>
[[nodiscard]] auto
brick_shape(std::uint64_t blocks) -> std::vector<std::uint64_t> {
  return {blocks, static_cast<std::uint64_t>(SBlock::MemZ),
          static_cast<std::uint64_t>(SBlock::MemY), static_cast<std::uint64_t>(SBlock::MemX),
          static_cast<std::uint64_t>(C)};
}

[[nodiscard]] inline auto
stored_levels(int level,
              int depth,
              const char* what) -> std::vector<int> {
  if (level == -1) {
    std::vector<int> all(static_cast<size_t>(depth));
    for (int l = 0; l < depth; ++l) {
      all[static_cast<size_t>(l)] = l;
    }
    return all;
  }
  if (level < 0 || level >= depth) {
    log::throw_with_log<std::invalid_argument>("{}: level {} is out of range [0, {})", what, level,
                                               depth);
  }
  return {level};
}

[[nodiscard]] inline auto
npz_entry_name(int level) -> std::string {
  return "level_" + std::to_string(level) + ".npy";
}

/**
 * Write one Block / Mgrid field: @p levels and @p hosts are parallel (one entry per grid
 * level); @p level selects one level (Mgrid) or -1 for all.
 */
template <typename T,
          int C,
          typename SBlock>
void
write_brick_field(WriterCore& core,
                  std::string_view name,
                  const std::vector<const Block<SBlock>*>& levels,
                  const std::vector<const Buffer<T>*>& hosts,
                  CheckpointFormat format,
                  int level) {
  constexpr const char* kWhat = "CheckpointWriter::add";
  core.check_new_field(name);
  const bool is_mgrid = core.grid().kind == GridKind::Mgrid;
  if (!is_mgrid && level != -1) {
    log::throw_with_log<std::invalid_argument>(
        "{}: field '{}': only Mgrid checkpoints can store a single level (got level {})", kWhat,
        name, level);
  }
  if (!is_mgrid && format == CheckpointFormat::Npz) {
    log::throw_with_log<std::invalid_argument>(
        "{}: field '{}': npz stores one array per level and is Mgrid-only; use bin or npy", kWhat,
        name);
  }
  const std::vector<int> stored = stored_levels(level, static_cast<int>(levels.size()), kWhat);
  std::vector<std::vector<BrickRef>> orders(levels.size());
  std::uint64_t total = 0;
  for (const int l : stored) {
    require_host_buffers<T, C>(*levels[static_cast<size_t>(l)], *hosts[static_cast<size_t>(l)],
                               kWhat);
    orders[static_cast<size_t>(l)] = canonical_bricks(*levels[static_cast<size_t>(l)]);
    total += orders[static_cast<size_t>(l)].size();
  }

  const std::string file = std::string(name) + "." + format_name(format);
  const std::string path = core.path_for(file);
  if (format == CheckpointFormat::Npz) {
    npy::NpzWriter npz(path);
    for (const int l : stored) {
      const auto& order = orders[static_cast<size_t>(l)];
      npz.begin_entry(npz_entry_name(l));
      const std::string header =
          npy::make_header(npy::descr<T>(), brick_shape<SBlock, C>(order.size()));
      npz.write(header.data(), header.size());
      write_level_payload<T, C, SBlock>(order, *hosts[static_cast<size_t>(l)],
                                        [&npz](const void* p, size_t n) {
                                          npz.write(p, n);
                                        });
      npz.end_entry();
    }
    npz.finish();
  } else {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
      log::throw_with_log<std::runtime_error>("{}: failed to open '{}' for writing", kWhat, path);
    }
    if (format == CheckpointFormat::Npy) {
      const std::string header = npy::make_header(npy::descr<T>(), brick_shape<SBlock, C>(total));
      out.write(header.data(), static_cast<std::streamsize>(header.size()));
    }
    for (const int l : stored) {
      write_level_payload<T, C, SBlock>(
          orders[static_cast<size_t>(l)], *hosts[static_cast<size_t>(l)],
          [&out](const void* p, size_t n) {
            out.write(static_cast<const char*>(p), static_cast<std::streamsize>(n));
          });
    }
    out.flush();
    if (!out.good()) {
      log::throw_with_log<std::runtime_error>("{}: write to '{}' failed", kWhat, path);
    }
  }

  FieldEntry entry;
  entry.name = std::string(name);
  entry.dtype = std::string(::carbon::io::detail::native_dtype_tag<T>());
  entry.components = C;
  entry.file = file;
  entry.format = format_name(format);
  entry.level = level;
  core.add_entry(std::move(entry));
}

/** Check a manifest entry against the bound field's @c (T, C) . */
template <typename T,
          int C>
void
require_entry_type(const FieldEntry& entry) {
  const char* tag = ::carbon::io::detail::native_dtype_tag<T>();
  if (entry.dtype != tag) {
    log::throw_with_log<std::invalid_argument>(
        "CheckpointReader::load: field '{}' dtype '{}' does not match bound Field's dtype '{}'",
        entry.name, entry.dtype, tag);
  }
  if (entry.components != C) {
    log::throw_with_log<std::invalid_argument>(
        "CheckpointReader::load: field '{}' components {} does not match bound Field's "
        "Components {}",
        entry.name, entry.components, C);
  }
}

/**
 * Read one Block / Mgrid field into @p hosts . Levels a single-level checkpoint does not
 * store are filled with @p default_value , which is then required.
 */
template <typename T,
          int C,
          typename SBlock>
void
read_brick_field(const ReaderCore& core,
                 std::string_view name,
                 const std::vector<const Block<SBlock>*>& levels,
                 const std::vector<Buffer<T>*>& hosts,
                 std::optional<T> default_value) {
  constexpr const char* kWhat = "CheckpointReader::load";
  const FieldEntry& entry = find_field(core.manifest(), name);
  require_entry_type<T, C>(entry);
  const CheckpointFormat format = format_from_name(entry.format);
  const int depth = static_cast<int>(levels.size());
  if (entry.level >= depth) {
    log::throw_with_log<std::runtime_error>("{}: field '{}' stores level {} of a {}-level grid",
                                            kWhat, name, entry.level, depth);
  }
  const std::vector<int> stored = stored_levels(entry.level, depth, kWhat);
  if (entry.level != -1 && !default_value.has_value()) {
    log::throw_with_log<std::invalid_argument>(
        "{}: field '{}' stores only level {}; pass a default value for the other levels", kWhat,
        name, entry.level);
  }
  std::vector<std::vector<BrickRef>> orders(levels.size());
  std::uint64_t total = 0;
  for (int l = 0; l < depth; ++l) {
    require_host_buffers<T, C>(*levels[static_cast<size_t>(l)], *hosts[static_cast<size_t>(l)],
                               kWhat);
  }
  for (const int l : stored) {
    orders[static_cast<size_t>(l)] = canonical_bricks(*levels[static_cast<size_t>(l)]);
    total += orders[static_cast<size_t>(l)].size();
  }

  const std::string path = core.path_for(entry.file);
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    log::throw_with_log<std::runtime_error>("{}: failed to open '{}' for reading", kWhat, path);
  }
  const auto read_exact = [&](void* p, size_t n) {
    in.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
    if (!in) {
      log::throw_with_log<std::runtime_error>(
          "{}: '{}' is truncated or does not match this grid's brick count", kWhat, path);
    }
  };

  if (format == CheckpointFormat::Npz) {
    const auto dir = npy::read_zip_directory(in, path);
    for (const int l : stored) {
      const std::string entry_name = npz_entry_name(l);
      const auto it = dir.find(entry_name);
      if (it == dir.end()) {
        log::throw_with_log<std::runtime_error>("{}: '{}' has no entry '{}'", kWhat, path,
                                                entry_name);
      }
      if (it->second.method != 0U) {
        log::throw_with_log<std::runtime_error>(
            "{}: '{}' entry '{}' is compressed; save with numpy.savez, not savez_compressed", kWhat,
            path, entry_name);
      }
      const auto& order = orders[static_cast<size_t>(l)];
      in.clear();
      in.seekg(static_cast<std::streamoff>(npy::zip_entry_data_offset(in, it->second, path)));
      const std::string what = "'" + path + "' entry '" + entry_name + "'";
      const npy::Header header = npy::read_header(in, what);
      npy::require_array(header, npy::descr<T>(), brick_shape<SBlock, C>(order.size()), what);
      if (header.raw.size() + order.size() * kBrickBytes<T, C, SBlock> != it->second.size) {
        log::throw_with_log<std::runtime_error>("{}: {} has trailing or missing bytes", kWhat,
                                                what);
      }
      std::uint32_t crc = npy::crc32_update(0U, header.raw.data(), header.raw.size());
      read_level_payload<T, C, SBlock>(order, *hosts[static_cast<size_t>(l)],
                                       [&](void* p, size_t n) {
                                         read_exact(p, n);
                                         crc = npy::crc32_update(crc, p, n);
                                       });
      if (crc != it->second.crc) {
        log::throw_with_log<std::runtime_error>("{}: {} fails its CRC check", kWhat, what);
      }
    }
  } else {
    in.seekg(0, std::ios::end);
    const auto file_size = static_cast<std::uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::uint64_t header_bytes = 0;
    if (format == CheckpointFormat::Npy) {
      const std::string what = "'" + path + "'";
      const npy::Header header = npy::read_header(in, what);
      npy::require_array(header, npy::descr<T>(), brick_shape<SBlock, C>(total), what);
      header_bytes = header.raw.size();
    }
    if (file_size != header_bytes + total * kBrickBytes<T, C, SBlock>) {
      log::throw_with_log<std::runtime_error>(
          "{}: '{}' holds {} bytes, expected {} for {} bricks; the file is truncated or does "
          "not match this grid",
          kWhat, path, file_size, header_bytes + total * kBrickBytes<T, C, SBlock>, total);
    }
    for (const int l : stored) {
      read_level_payload<T, C, SBlock>(orders[static_cast<size_t>(l)],
                                       *hosts[static_cast<size_t>(l)], read_exact);
    }
  }

  if (entry.level != -1) {
    for (int l = 0; l < depth; ++l) {
      if (l != entry.level) {
        fill_level<T, C>(*levels[static_cast<size_t>(l)], *hosts[static_cast<size_t>(l)],
                         *default_value);
      }
    }
  }
}

}  // namespace carbon::checkpoint_detail
