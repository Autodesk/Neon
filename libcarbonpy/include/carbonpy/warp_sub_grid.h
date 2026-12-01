#pragma once

#include "carbonpy/warp_carbon.h"

namespace carbon_warp {

#define CARBON_SUB_POD_BINARY_CTOR(TypeName)             \
  CARBON_WARP_HD TypeName() = default;                   \
  CARBON_WARP_HD TypeName(const char* bytes, size_t n) { \
    if (n == sizeof(*this)) {                            \
      memcpy(this, bytes, n);                            \
    }                                                    \
  }

// Per-(GPU, data view) span of a carbon::SubGrid<Dense>. The lane table holds
// carbon::Dense::Idx entries (int64 x, y, buffer-relative z) on the device.
struct CarbonSubDenseSpan {
  uint64_t table_ptr;
  int64_t lane_offset;
  int64_t lane_count;
  int64_t halo_z;
  CARBON_SUB_POD_BINARY_CTOR(CarbonSubDenseSpan)
};

// SubGrid cell: the parent dense cell plus its lane in the packed SubGrid storage.
struct CarbonSubDenseIdx {
  CarbonDenseIdx parent;
  int64_t lane;
  CARBON_SUB_POD_BINARY_CTOR(CarbonSubDenseIdx)
};

#define CARBON_SUB_PARTITION(Suffix)                       \
  struct CarbonSubPartition##Suffix {                      \
    uint64_t data_ptr;                                     \
    int64_t count;                                         \
    CARBON_SUB_POD_BINARY_CTOR(CarbonSubPartition##Suffix) \
  };

CARBON_SUB_PARTITION(F32)
CARBON_SUB_PARTITION(F64)
CARBON_SUB_PARTITION(I32)
CARBON_SUB_PARTITION(I64)
CARBON_SUB_PARTITION(U8)

#undef CARBON_SUB_PARTITION
#undef CARBON_SUB_POD_BINARY_CTOR

namespace ops {

#define CARBON_SUB_DENSE_OPS(Suffix, ValueType)                                                    \
  CARBON_WARP_HD auto read(const CarbonDensePartition##Suffix& part, const CarbonSubDenseIdx& idx, \
                           int component_id) -> ValueType {                                        \
    return read(part, idx.parent, component_id);                                                   \
  }                                                                                                \
  CARBON_WARP_HD void write(const CarbonDensePartition##Suffix& part,                              \
                            const CarbonSubDenseIdx& idx, int component_id, ValueType value) {     \
    write(part, idx.parent, component_id, value);                                                  \
  }                                                                                                \
  CARBON_WARP_HD auto global_idx(const CarbonDensePartition##Suffix& part,                         \
                                 const CarbonSubDenseIdx& idx) -> CarbonIndex3 {                   \
    return global_idx(part, idx.parent);                                                           \
  }                                                                                                \
  CARBON_WARP_HD auto read_ngh(const CarbonDensePartition##Suffix& part,                           \
                               const CarbonSubDenseIdx& idx, int ox, int oy, int oz,               \
                               int component_id, ValueType alternative) -> ValueType {             \
    return read_ngh(part, idx.parent, ox, oy, oz, component_id, alternative);                      \
  }                                                                                                \
  CARBON_WARP_HD auto read(const CarbonSubPartition##Suffix& part, const CarbonSubDenseIdx& idx,   \
                           int component_id) -> ValueType {                                        \
    auto* mem = reinterpret_cast<ValueType*>(static_cast<uintptr_t>(part.data_ptr));               \
    return mem[static_cast<int64_t>(component_id) * part.count + idx.lane];                        \
  }                                                                                                \
  CARBON_WARP_HD void write(const CarbonSubPartition##Suffix& part, const CarbonSubDenseIdx& idx,  \
                            int component_id, ValueType value) {                                   \
    auto* mem = reinterpret_cast<ValueType*>(static_cast<uintptr_t>(part.data_ptr));               \
    mem[static_cast<int64_t>(component_id) * part.count + idx.lane] = value;                       \
  }

CARBON_SUB_DENSE_OPS(F32,
                     float)
CARBON_SUB_DENSE_OPS(F64,
                     double)
CARBON_SUB_DENSE_OPS(I32,
                     int32_t)
CARBON_SUB_DENSE_OPS(I64,
                     int64_t)
CARBON_SUB_DENSE_OPS(U8,
                     uint8_t)

#undef CARBON_SUB_DENSE_OPS

#if defined(__CUDA_ARCH__)
// One thread per lane of the span's data view.
CARBON_WARP_HD auto
set_from_thread(const CarbonSubDenseSpan& span,
                bool& active) -> CarbonSubDenseIdx {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  active = i < span.lane_count;
  CarbonSubDenseIdx idx{};
  if (!active) {
    return idx;
  }
  const int64_t lane = span.lane_offset + i;
  const auto* cell =
      reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(span.table_ptr)) + 3 * lane;
  idx.parent.ix = cell[0];
  idx.parent.iy = cell[1];
  idx.parent.iz = cell[2] - span.halo_z;
  idx.lane = lane;
  return idx;
}
#endif  // __CUDA_ARCH__

}  // namespace ops
}  // namespace carbon_warp
