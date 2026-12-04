#include <carbonpy/sub_grid.h>

#include <carbonpy/detail/field_box.h>
#include <carbonpy/detail/sub_grid_box.h>

#include <carbon/carbon.h>

#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {

using carbonpy::detail::dispatch_dtype;
using carbonpy::detail::Dtype_U8;
using carbonpy::detail::FieldBox;
using SubDense = carbon::SubGrid<carbon::Dense>;

static_assert(sizeof(carbon::Dense::Idx) == sizeof(carbon_warp::CarbonDenseLaneEntry),
              "warp_sub_grid.h reads the lane table as CarbonDenseLaneEntry");
static_assert(alignof(carbon::Dense::Idx) == alignof(carbon_warp::CarbonDenseLaneEntry),
              "Dense::Idx and CarbonDenseLaneEntry must share alignment");

struct SubGridBox {
  SubDense grid;
};

struct SubFieldBox {
  int dtype{};
  int components{};
  void* field{};
};

auto
int_to_view(int v) -> carbon::DataView {
  switch (v) {
    case 1:
      return carbon::DataView::Internal;
    case 2:
      return carbon::DataView::Boundary;
    default:
      return carbon::DataView::Standard;
  }
}

#define CARBON_SUB_FOR_EACH_COMPONENT_COUNT(X) \
  X(1)                                         \
  X(2)                                         \
  X(3)                                         \
  X(4)

template <typename T,
          typename Fn>
auto
with_sub_field(void* field,
               int components,
               Fn&& fn) -> int {
  switch (components) {
#define CARBON_CASE(C) \
  case C:              \
    return fn(static_cast<SubDense::Field<T, C>*>(field));
    CARBON_SUB_FOR_EACH_COMPONENT_COUNT(CARBON_CASE)
#undef CARBON_CASE
    default:
      return -1;
  }
}

auto
download_labels(const carbon::Dense& dense,
                carbon::Dense::Field<uint8_t,
                                     1>& labels) -> carbon::Buffer<uint8_t> {
  carbon::System sys = dense.system();
  auto host_allocs = sys.make_vector([&](size_t g) {
    return carbon::Cpu::buffer<uint8_t>(labels.gpu_buffers()[g].size());
  });
  auto host = carbon::detail::BufferGroup<uint8_t>::from_vector(std::move(host_allocs));
  carbon::Stream stream = sys.stream();
  carbon::Transfer<uint8_t> download(sys, labels.gpu_buffers(), host);
  download(stream);
  stream.wait();
  return host;
}

}  // namespace

extern "C" auto
carbonpy_dense_sub_grid_new(void** handle,
                            void* dense_handle,
                            void* label_field_handle,
                            const uint8_t* labels,
                            int label_count,
                            const char* name) -> int {
  if (handle == nullptr || dense_handle == nullptr || label_field_handle == nullptr ||
      labels == nullptr || label_count <= 0) {
    return -1;
  }
  try {
    auto* dense = static_cast<carbon::Dense*>(dense_handle);
    auto* label_box = static_cast<FieldBox*>(label_field_handle);
    if (label_box->dtype != Dtype_U8 || label_box->components != 1 ||
        label_box->dense != dense_handle) {
      std::fprintf(stderr,
                   "carbonpy_dense_sub_grid_new: labels must be a 1-component uint8 field of "
                   "the same Dense grid\n");
      return -1;
    }
    auto* label_field = static_cast<carbon::Dense::Field<uint8_t, 1>*>(label_box->field);

    carbon::RegionMask mask = carbon::RegionMask::none();
    for (int i = 0; i < label_count; ++i) {
      mask |= carbon::RegionMask::from_label(labels[i]);
    }

    const carbon::Buffer<uint8_t> host = download_labels(*dense, *label_field);
    std::vector<std::vector<uint8_t>> flags(dense->spans().size());
    std::vector<const uint8_t*> flag_ptrs;
    for (size_t g = 0; g < flags.size(); ++g) {
      const uint8_t* src = host[g].data();
      flags[g].resize(host[g].size());
      for (size_t k = 0; k < flags[g].size(); ++k) {
        flags[g][k] = mask.test(src[k]) ? uint8_t{1} : uint8_t{0};
      }
      flag_ptrs.push_back(flags[g].data());
    }
    auto box = std::make_unique<SubGridBox>();
    box->grid = carbon::detail::sub_grid::Builder::from_host_flags(
        *dense, flag_ptrs, mask, name != nullptr ? name : "sub_grid");
    *handle = box.release();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "carbonpy_dense_sub_grid_new: %s\n", e.what());
    return -1;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_sub_grid_delete(void** handle) -> int {
  if (handle == nullptr || *handle == nullptr) {
    return -1;
  }
  delete static_cast<SubGridBox*>(*handle);
  *handle = nullptr;
  return 0;
}

extern "C" auto
carbonpy_sub_grid_count(void* handle,
                        int gpu,
                        int64_t* count,
                        int64_t* internal_count) -> int {
  if (handle == nullptr || gpu < 0) {
    return -1;
  }
  try {
    const auto& grid = static_cast<SubGridBox*>(handle)->grid;
    if (count != nullptr) {
      *count = grid.count(static_cast<size_t>(gpu));
    }
    if (internal_count != nullptr) {
      *internal_count = grid.internal_count(static_cast<size_t>(gpu));
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_sub_grid_get_span(void* handle,
                           int gpu,
                           int data_view,
                           CarbonSubDenseSpan* out_span) -> int {
  if (handle == nullptr || out_span == nullptr || gpu < 0) {
    return -1;
  }
  try {
    const auto& grid = static_cast<SubGridBox*>(handle)->grid;
    const auto& spans = grid.spans();
    if (static_cast<size_t>(gpu) >= spans.size()) {
      return -1;
    }
    const auto& span = spans[static_cast<size_t>(gpu)];
    const auto view = int_to_view(data_view);
    out_span->table_ptr = reinterpret_cast<uint64_t>(span.sub().table());
    out_span->lane_offset = span.sub().lane_offset(view);
    out_span->lane_count = span.sub().lane_count(view);
    out_span->halo_z = span.halo_z();
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_sub_grid_global_locations(void* handle,
                                   int gpu,
                                   int64_t* out) -> int {
  if (handle == nullptr || out == nullptr || gpu < 0) {
    return -1;
  }
  try {
    const auto& grid = static_cast<SubGridBox*>(handle)->grid;
    const auto g = static_cast<size_t>(gpu);
    const int64_t n = grid.count(g);
    for (int64_t lane = 0; lane < n; ++lane) {
      const carbon::int64_3d p = grid.global_location(g, lane);
      out[3 * lane + 0] = p.x;
      out[3 * lane + 1] = p.y;
      out[3 * lane + 2] = p.z;
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_sub_grid_field_new(void** handle,
                            void* sub_grid_handle,
                            int components,
                            int dtype) -> int {
  if (handle == nullptr || sub_grid_handle == nullptr) {
    return -1;
  }
  try {
    const auto& grid = static_cast<SubGridBox*>(sub_grid_handle)->grid;
    auto box = std::make_unique<SubFieldBox>();
    box->dtype = dtype;
    box->components = components;
    const int rc = dispatch_dtype(dtype, [&]<typename T>() -> int {
      switch (components) {
#define CARBON_CASE(C)                                                            \
  case C:                                                                         \
    box->field = new SubDense::Field<T, C>(                                       \
        grid.newField<T, C>(carbon::MemorySide::Device, grid.name() + "_field")); \
    return 0;
        CARBON_SUB_FOR_EACH_COMPONENT_COUNT(CARBON_CASE)
#undef CARBON_CASE
        default:
          return -1;
      }
    });
    if (rc != 0) {
      return rc;
    }
    *handle = box.release();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "carbonpy_sub_grid_field_new: %s\n", e.what());
    return -1;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_sub_grid_field_delete(void** handle) -> int {
  if (handle == nullptr || *handle == nullptr) {
    return -1;
  }
  auto* box = static_cast<SubFieldBox*>(*handle);
  if (box->field != nullptr) {
    dispatch_dtype(box->dtype, [&]<typename T>() -> int {
      return with_sub_field<T>(box->field, box->components, [](auto* field) -> int {
        delete field;
        return 0;
      });
    });
  }
  delete box;
  *handle = nullptr;
  return 0;
}

extern "C" auto
carbonpy_sub_grid_field_get_partition(void* field_handle,
                                      int gpu,
                                      CarbonSubPartition* out_part) -> int {
  if (field_handle == nullptr || out_part == nullptr || gpu < 0) {
    return -1;
  }
  try {
    auto* box = static_cast<SubFieldBox*>(field_handle);
    return dispatch_dtype(box->dtype, [&]<typename T>() -> int {
      return with_sub_field<T>(box->field, box->components, [&](auto* field) -> int {
        const auto& parts = field->partitions();
        if (static_cast<size_t>(gpu) >= parts.size()) {
          return -1;
        }
        out_part->data_ptr = reinterpret_cast<uint64_t>(parts[static_cast<size_t>(gpu)].ptr());
        out_part->count = field->sub_grid().count(static_cast<size_t>(gpu));
        return 0;
      });
    });
  } catch (...) {
    return -1;
  }
}

namespace carbonpy::detail {

auto
sub_grid_mask(void* sub_grid_handle) -> carbon::RegionMask {
  return static_cast<SubGridBox*>(sub_grid_handle)->grid.mask();
}

auto
append_sub_grid_token(std::vector<carbon::AccessToken>& tokens,
                      void* field_handle,
                      carbon::AccessMode mode,
                      carbon::AccessPattern pattern) -> int {
  if (field_handle == nullptr || pattern != carbon::AccessPattern::Map) {
    return -1;
  }
  auto* box = static_cast<SubFieldBox*>(field_handle);
  return dispatch_dtype(box->dtype, [&]<typename T>() -> int {
    return with_sub_field<T>(box->field, box->components, [&](auto* field) -> int {
      tokens.push_back(carbon::AccessToken{field->gpu_buffers().get_uid(),
                                           carbon::ResourceKind::Field,
                                           mode,
                                           pattern,
                                           field->name(),
                                           {},
                                           {},
                                           field->sub_grid().mask()});
      return 0;
    });
  });
}

}  // namespace carbonpy::detail
