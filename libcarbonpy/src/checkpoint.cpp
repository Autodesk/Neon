#include <carbonpy/checkpoint.h>

#include <carbonpy/detail/field_box.h>

#include <carbon/block.h>
#include <carbon/checkpoint.h>
#include <carbon/cpu.h>
#include <carbon/dense.h>
#include <carbon/detail/block/static_block.h>
#include <carbon/mgrid.h>
#include <carbon/system.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

using BlockGrid = carbon::Block<carbon::detail::block::DefaultStaticBlock>;
using MGrid = carbon::MultiResBlock<carbon::DefaultMultiResBlock>;
using carbonpy::detail::dispatch_dtype;
using carbonpy::detail::FieldBox;
using carbonpy::detail::MgridFieldBox;

enum GridKindCode : int {
  Kind_Dense = 0,
  Kind_Block = 1,
  Kind_Mgrid = 2,
  Kind_DenseDisg = 3,
};

constexpr int kInvalidArgument = -2;
constexpr int kOutOfRange = -3;
constexpr int kOtherError = -4;

thread_local std::string g_last_error;

/** Run @p fn , mapping a carbon exception to its return code and recording its message. */
template <typename Fn>
auto
guarded(Fn&& fn) -> int {
  try {
    g_last_error.clear();
    return fn();
  } catch (const std::invalid_argument& e) {
    g_last_error = e.what();
    return kInvalidArgument;
  } catch (const std::out_of_range& e) {
    g_last_error = e.what();
    return kOutOfRange;
  } catch (const std::exception& e) {
    g_last_error = e.what();
    return kOtherError;
  } catch (...) {
    g_last_error = "unknown error";
    return kOtherError;
  }
}

auto
to_format(int format) -> carbon::CheckpointFormat {
  switch (format) {
    case 0:
      return carbon::CheckpointFormat::Bin;
    case 1:
      return carbon::CheckpointFormat::Npy;
    case 2:
      return carbon::CheckpointFormat::Npz;
    default:
      throw std::invalid_argument("checkpoint: unknown format code " + std::to_string(format) +
                                  " (expected 0 = bin, 1 = npy, 2 = npz)");
  }
}

auto
format_code(carbon::CheckpointFormat format) -> int {
  switch (format) {
    case carbon::CheckpointFormat::Npy:
      return 1;
    case carbon::CheckpointFormat::Npz:
      return 2;
    default:
      return 0;
  }
}

/** A host copy of every per-GPU buffer of @p device , same sizes. */
template <typename T>
auto
download(const carbon::System& system,
         const carbon::Buffer<T>& device) -> carbon::Buffer<T> {
  std::vector<carbon::detail::Allocation<T>> allocs;
  allocs.reserve(device.size());
  for (size_t g = 0; g < device.size(); ++g) {
    allocs.emplace_back(carbon::Cpu::buffer<T>(device[g].size()));
  }
  auto host = carbon::Buffer<T>::from_vector(std::move(allocs));
  carbon::checkpoint_detail::sync_buffers(system, device, host);
  return host;
}

/** Per-level device buffers of a field: one for Dense / Block, one per level for Mgrid. */
template <typename Grid,
          typename FieldT>
auto
device_levels(FieldT& field) -> std::vector<carbon::Buffer<typename FieldT::value_type>*> {
  using T = typename FieldT::value_type;
  if constexpr (carbon::checkpoint_detail::kIsMgrid<Grid>) {
    std::vector<carbon::Buffer<T>*> levels;
    for (int l = 0; l < field.depth(); ++l) {
      levels.push_back(&field.level_field(l).gpu_buffers());
    }
    return levels;
  } else {
    return {&field.gpu_buffers()};
  }
}

template <typename Grid,
          typename T,
          int C>
void
writer_add(carbon::CheckpointWriter<Grid>& writer,
           const Grid& grid,
           void* field,
           const char* name,
           carbon::CheckpointFormat format,
           int level) {
  auto& f = *static_cast<typename Grid::template Field<T, C>*>(field);
  const auto devices = device_levels<Grid>(f);
  std::vector<carbon::Buffer<T>> hosts(devices.size());
  std::vector<const carbon::Buffer<T>*> ptrs;
  for (size_t l = 0; l < devices.size(); ++l) {
    if (level == -1 || level == static_cast<int>(l)) {
      hosts[l] = download(grid.system(), *devices[l]);
    }
    ptrs.push_back(&hosts[l]);
  }
  writer.template add_host<T, C>(name, ptrs, format, level);
}

template <typename Grid,
          typename T,
          int C>
void
reader_load(carbon::CheckpointReader<Grid>& reader,
            const Grid& grid,
            void* field,
            const char* name,
            const void* default_value) {
  auto& f = *static_cast<typename Grid::template Field<T, C>*>(field);
  std::optional<T> fill;
  if (default_value != nullptr) {
    T v{};
    std::memcpy(&v, default_value, sizeof(T));
    fill = v;
  }
  const auto devices = device_levels<Grid>(f);
  std::vector<carbon::Buffer<T>> hosts;
  std::vector<carbon::Buffer<T>*> ptrs;
  hosts.reserve(devices.size());
  for (const auto* d : devices) {
    hosts.push_back(download(grid.system(), *d));
  }
  for (auto& h : hosts) {
    ptrs.push_back(&h);
  }
  reader.template load_host<T, C>(name, ptrs, fill);
  for (size_t l = 0; l < devices.size(); ++l) {
    carbon::checkpoint_detail::sync_buffers(grid.system(), hosts[l], *devices[l]);
  }
}

/** Invoke @p fn.operator()<T, C>() for the field box's dtype and component count. */
template <typename Box,
          typename Fn>
auto
dispatch_field(const Box& box,
               Fn&& fn) -> int {
  return dispatch_dtype(box.dtype, [&]<typename T>() -> int {
    switch (box.components) {
#define CARBON_CASE(C)              \
  case C:                           \
    fn.template operator()<T, C>(); \
    return 0;
      CARBON_FOR_EACH_COMPONENT_COUNT(CARBON_CASE)
#undef CARBON_CASE
      default:
        throw std::invalid_argument("checkpoint: unsupported component count " +
                                    std::to_string(box.components));
    }
  });
}

template <typename Grid>
struct Writer {
  const Grid* grid;
  std::unique_ptr<carbon::CheckpointWriter<Grid>> writer;
};

template <typename Grid>
struct Reader {
  const Grid* grid;
  std::unique_ptr<carbon::CheckpointReader<Grid>> reader;
};

using AnyWriter = std::variant<Writer<carbon::Dense>, Writer<BlockGrid>, Writer<MGrid>>;
using AnyReader = std::variant<Reader<carbon::Dense>, Reader<BlockGrid>, Reader<MGrid>>;

template <template <typename> class Slot,
          typename Variant,
          typename Make>
auto
make_slot(int kind,
          void* grid,
          Make&& make) -> Variant {
  switch (kind) {
    case Kind_Dense: {
      const auto* g = static_cast<const carbon::Dense*>(grid);
      return Slot<carbon::Dense>{g, make(*g)};
    }
    case Kind_Block: {
      const auto* g = static_cast<const BlockGrid*>(grid);
      return Slot<BlockGrid>{g, make(*g)};
    }
    case Kind_Mgrid: {
      const auto* g = static_cast<const MGrid*>(grid);
      return Slot<MGrid>{g, make(*g)};
    }
    default:
      throw std::invalid_argument("checkpoint: unknown grid kind code " + std::to_string(kind));
  }
}

template <typename Grid,
          typename Fn>
auto
with_field(void* field_handle,
           Fn&& fn) -> int {
  if constexpr (carbon::checkpoint_detail::kIsMgrid<Grid>) {
    const auto& box = *static_cast<MgridFieldBox*>(field_handle);
    return dispatch_field(box, [&]<typename T, int C>() {
      fn.template operator()<T, C>(box.field);
    });
  } else {
    const auto& box = *static_cast<FieldBox*>(field_handle);
    return dispatch_field(box, [&]<typename T, int C>() {
      fn.template operator()<T, C>(box.field);
    });
  }
}

auto
copy_string(const std::string& s,
            char* out,
            int capacity) -> int {
  if (out == nullptr || capacity <= 0) {
    return -1;
  }
  const size_t n = std::min(s.size(), static_cast<size_t>(capacity - 1));
  std::memcpy(out, s.data(), n);
  out[n] = '\0';
  return 0;
}

template <typename Fn>
auto
with_reader(void* handle,
            Fn&& fn) -> int {
  if (handle == nullptr) {
    return -1;
  }
  return guarded([&]() -> int {
    return std::visit(
        [&](auto& slot) -> int {
          return fn(*slot.reader);
        },
        *static_cast<AnyReader*>(handle));
  });
}

}  // namespace

extern "C" auto
carbonpy_checkpoint_last_error() -> const char* {
  return g_last_error.c_str();
}

extern "C" auto
carbonpy_checkpoint_writer_new(void** handle,
                               int kind,
                               void* grid_handle,
                               const char* dir,
                               int64_t step,
                               double time) -> int {
  if (handle == nullptr || grid_handle == nullptr || dir == nullptr) {
    return -1;
  }
  return guarded([&]() -> int {
    auto writer = std::make_unique<AnyWriter>(
        make_slot<Writer, AnyWriter>(kind, grid_handle, [&](const auto& grid) {
          using Grid = std::decay_t<decltype(grid)>;
          return std::make_unique<carbon::CheckpointWriter<Grid>>(dir, grid, step, time);
        }));
    *handle = writer.release();
    return 0;
  });
}

extern "C" auto
carbonpy_checkpoint_writer_add(void* handle,
                               const char* name,
                               void* field_handle,
                               int format,
                               int level) -> int {
  if (handle == nullptr || name == nullptr || field_handle == nullptr) {
    return -1;
  }
  return guarded([&]() -> int {
    const carbon::CheckpointFormat fmt = to_format(format);
    return std::visit(
        [&](auto& slot) -> int {
          using Grid = std::decay_t<decltype(*slot.grid)>;
          return with_field<Grid>(field_handle, [&]<typename T, int C>(void* field) {
            writer_add<Grid, T, C>(*slot.writer, *slot.grid, field, name, fmt, level);
          });
        },
        *static_cast<AnyWriter*>(handle));
  });
}

extern "C" auto
carbonpy_checkpoint_writer_commit(void* handle) -> int {
  if (handle == nullptr) {
    return -1;
  }
  return guarded([&]() -> int {
    std::visit(
        [](auto& slot) {
          slot.writer->commit();
        },
        *static_cast<AnyWriter*>(handle));
    return 0;
  });
}

extern "C" auto
carbonpy_checkpoint_writer_delete(void** handle) -> int {
  if (handle == nullptr || *handle == nullptr) {
    return -1;
  }
  delete static_cast<AnyWriter*>(*handle);
  *handle = nullptr;
  return 0;
}

extern "C" auto
carbonpy_checkpoint_reader_new(void** handle,
                               int kind,
                               void* grid_handle,
                               const char* dir) -> int {
  if (handle == nullptr || grid_handle == nullptr || dir == nullptr) {
    return -1;
  }
  return guarded([&]() -> int {
    auto reader = std::make_unique<AnyReader>(
        make_slot<Reader, AnyReader>(kind, grid_handle, [&](const auto& grid) {
          using Grid = std::decay_t<decltype(grid)>;
          return std::make_unique<carbon::CheckpointReader<Grid>>(dir, grid);
        }));
    *handle = reader.release();
    return 0;
  });
}

extern "C" auto
carbonpy_checkpoint_reader_step(void* handle,
                                int64_t* out) -> int {
  if (out == nullptr) {
    return -1;
  }
  return with_reader(handle, [&](const auto& r) -> int {
    *out = r.step();
    return 0;
  });
}

extern "C" auto
carbonpy_checkpoint_reader_time(void* handle,
                                double* out) -> int {
  if (out == nullptr) {
    return -1;
  }
  return with_reader(handle, [&](const auto& r) -> int {
    *out = r.time();
    return 0;
  });
}

extern "C" auto
carbonpy_checkpoint_reader_topology_id(void* handle,
                                       uint64_t* out) -> int {
  if (out == nullptr) {
    return -1;
  }
  return with_reader(handle, [&](const auto& r) -> int {
    *out = r.topology_id();
    return 0;
  });
}

extern "C" auto
carbonpy_checkpoint_reader_field_count(void* handle,
                                       int* out) -> int {
  if (out == nullptr) {
    return -1;
  }
  return with_reader(handle, [&](const auto& r) -> int {
    *out = static_cast<int>(r.field_names().size());
    return 0;
  });
}

extern "C" auto
carbonpy_checkpoint_reader_field_name(void* handle,
                                      int index,
                                      char* out,
                                      int capacity) -> int {
  return with_reader(handle, [&](const auto& r) -> int {
    const auto names = r.field_names();
    if (index < 0 || static_cast<size_t>(index) >= names.size()) {
      throw std::out_of_range("checkpoint: field index " + std::to_string(index) +
                              " is out of range");
    }
    return copy_string(names[static_cast<size_t>(index)], out, capacity);
  });
}

extern "C" auto
carbonpy_checkpoint_reader_field_info(void* handle,
                                      const char* name,
                                      char* dtype_out,
                                      int dtype_capacity,
                                      int* components,
                                      int* format,
                                      int* level) -> int {
  if (name == nullptr || components == nullptr || format == nullptr || level == nullptr) {
    return -1;
  }
  return with_reader(handle, [&](const auto& r) -> int {
    const auto& entry = r.field_entry(name);
    *components = entry.components;
    *format = format_code(carbon::checkpoint_detail::format_from_name(entry.format));
    *level = entry.level;
    return copy_string(entry.dtype, dtype_out, dtype_capacity);
  });
}

extern "C" auto
carbonpy_checkpoint_reader_load(void* handle,
                                const char* name,
                                void* field_handle,
                                const void* default_value) -> int {
  if (handle == nullptr || name == nullptr || field_handle == nullptr) {
    return -1;
  }
  return guarded([&]() -> int {
    return std::visit(
        [&](auto& slot) -> int {
          using Grid = std::decay_t<decltype(*slot.grid)>;
          return with_field<Grid>(field_handle, [&]<typename T, int C>(void* field) {
            reader_load<Grid, T, C>(*slot.reader, *slot.grid, field, name, default_value);
          });
        },
        *static_cast<AnyReader*>(handle));
  });
}

extern "C" auto
carbonpy_checkpoint_reader_delete(void** handle) -> int {
  if (handle == nullptr || *handle == nullptr) {
    return -1;
  }
  delete static_cast<AnyReader*>(*handle);
  *handle = nullptr;
  return 0;
}

extern "C" auto
carbonpy_checkpoint_grid_info(const char* dir,
                              int* kind,
                              int64_t* extent_xyz,
                              int* depth,
                              int* ref_factor) -> int {
  if (dir == nullptr || kind == nullptr || extent_xyz == nullptr || depth == nullptr ||
      ref_factor == nullptr) {
    return -1;
  }
  return guarded([&]() -> int {
    namespace cd = carbon::checkpoint_detail;
    const cd::Manifest m = cd::read_manifest(dir);
    if (!m.has_grid) {
      *kind = Kind_Dense;
      std::copy(m.global_extent, m.global_extent + 3, extent_xyz);
      *depth = 1;
      *ref_factor = 1;
      return 0;
    }
    switch (m.grid.kind) {
      case cd::GridKind::Dense:
        *kind = Kind_Dense;
        break;
      case cd::GridKind::DenseDisg:
        *kind = Kind_DenseDisg;
        break;
      case cd::GridKind::Block:
        *kind = Kind_Block;
        break;
      case cd::GridKind::Mgrid:
        *kind = Kind_Mgrid;
        break;
    }
    std::copy(m.grid.extent, m.grid.extent + 3, extent_xyz);
    *depth = m.grid.depth;
    *ref_factor = m.grid.ref_factor;
    return 0;
  });
}

extern "C" auto
carbonpy_block_new_from_checkpoint(void** handle,
                                   void* system_handle,
                                   const char* dir) -> int {
  if (handle == nullptr || system_handle == nullptr || dir == nullptr) {
    return -1;
  }
  return guarded([&]() -> int {
    const auto& sys = *static_cast<carbon::System*>(system_handle);
    *handle =
        new BlockGrid(carbon::checkpoint::load_block<carbon::detail::block::DefaultStaticBlock>(
            sys, dir, "carbonpy_block"));
    return 0;
  });
}

extern "C" auto
carbonpy_mgrid_new_from_checkpoint(void** handle,
                                   void* system_handle,
                                   const char* dir) -> int {
  if (handle == nullptr || system_handle == nullptr || dir == nullptr) {
    return -1;
  }
  return guarded([&]() -> int {
    const auto& sys = *static_cast<carbon::System*>(system_handle);
    *handle = new MGrid(
        carbon::checkpoint::load_mgrid<carbon::DefaultMultiResBlock>(sys, dir, "carbonpy_mgrid"));
    return 0;
  });
}
