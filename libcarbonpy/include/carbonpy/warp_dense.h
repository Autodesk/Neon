#pragma once

#include "carbonpy/warp_partition_types.h"
#include "carbonpy/warp_values.h"

namespace carbon_warp {

CARBON_WARP_HD auto
carbon_dense_haloed_z(const CarbonDenseSpan& span) -> int32_t {
  return span.logic_z + 2 * span.halo_z;
}

CARBON_WARP_HD auto
carbon_dense_storage_elements(const CarbonDenseSpan& span) -> int64_t {
  return static_cast<int64_t>(carbon_dense_haloed_z(span)) * span.pitch_xy;
}

CARBON_WARP_HD auto
carbon_dense_linear_offset(const CarbonDenseSpan& span,
                           int32_t ix,
                           int32_t iy,
                           int32_t iz,
                           int component_id) -> int64_t {
  const int32_t bz = span.halo_z + iz;
  return static_cast<int64_t>(component_id) * carbon_dense_storage_elements(span) +
         static_cast<int64_t>(bz) * span.pitch_xy +
         static_cast<int64_t>(iy) * static_cast<int64_t>(span.logic_x) + static_cast<int64_t>(ix);
}

CARBON_WARP_HD auto
carbon_dense_partition_read_f32(const CarbonDensePartitionF32& part,
                                const CarbonDenseSpan& span,
                                int32_t ix,
                                int32_t iy,
                                int32_t iz,
                                int component_id) -> float {
  auto* mem = reinterpret_cast<float*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)];
}

CARBON_WARP_HD void
carbon_dense_partition_write_f32(const CarbonDensePartitionF32& part,
                                 const CarbonDenseSpan& span,
                                 int32_t ix,
                                 int32_t iy,
                                 int32_t iz,
                                 int component_id,
                                 float value) {
  auto* mem = reinterpret_cast<float*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)] = value;
}

CARBON_WARP_HD auto
carbon_dense_partition_read_f64(const CarbonDensePartitionF64& part,
                                const CarbonDenseSpan& span,
                                int32_t ix,
                                int32_t iy,
                                int32_t iz,
                                int component_id) -> double {
  auto* mem = reinterpret_cast<double*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)];
}

CARBON_WARP_HD void
carbon_dense_partition_write_f64(const CarbonDensePartitionF64& part,
                                 const CarbonDenseSpan& span,
                                 int32_t ix,
                                 int32_t iy,
                                 int32_t iz,
                                 int component_id,
                                 double value) {
  auto* mem = reinterpret_cast<double*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)] = value;
}

CARBON_WARP_HD auto
carbon_dense_partition_read_i32(const CarbonDensePartitionI32& part,
                                const CarbonDenseSpan& span,
                                int32_t ix,
                                int32_t iy,
                                int32_t iz,
                                int component_id) -> int32_t {
  auto* mem = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)];
}

CARBON_WARP_HD void
carbon_dense_partition_write_i32(const CarbonDensePartitionI32& part,
                                 const CarbonDenseSpan& span,
                                 int32_t ix,
                                 int32_t iy,
                                 int32_t iz,
                                 int component_id,
                                 int32_t value) {
  auto* mem = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)] = value;
}

CARBON_WARP_HD auto
carbon_dense_partition_read_i64(const CarbonDensePartitionI64& part,
                                const CarbonDenseSpan& span,
                                int32_t ix,
                                int32_t iy,
                                int32_t iz,
                                int component_id) -> int64_t {
  auto* mem = reinterpret_cast<int64_t*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)];
}

CARBON_WARP_HD void
carbon_dense_partition_write_i64(const CarbonDensePartitionI64& part,
                                 const CarbonDenseSpan& span,
                                 int32_t ix,
                                 int32_t iy,
                                 int32_t iz,
                                 int component_id,
                                 int64_t value) {
  auto* mem = reinterpret_cast<int64_t*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)] = value;
}

CARBON_WARP_HD auto
carbon_dense_partition_read_u8(const CarbonDensePartitionU8& part,
                               const CarbonDenseSpan& span,
                               int32_t ix,
                               int32_t iy,
                               int32_t iz,
                               int component_id) -> uint8_t {
  auto* mem = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)];
}

CARBON_WARP_HD void
carbon_dense_partition_write_u8(const CarbonDensePartitionU8& part,
                                const CarbonDenseSpan& span,
                                int32_t ix,
                                int32_t iy,
                                int32_t iz,
                                int component_id,
                                uint8_t value) {
  auto* mem = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_linear_offset(span, ix, iy, iz, component_id)] = value;
}

struct CarbonDenseIdx {
  int32_t ix;
  int32_t iy;
  int32_t iz;
  /** Component-0 element offset of the cell: (halo_z + iz) * pitch_xy + iy * logic_x + ix. */
  int64_t offset;
  CARBON_WARP_POD_CTOR(CarbonDenseIdx)
};

/** Neighbour / component address from a stored centre offset: c * storage + centre + delta. */
CARBON_WARP_HD auto
carbon_dense_element_offset(const CarbonDenseSpan& span,
                            int64_t centre,
                            int ox,
                            int oy,
                            int oz,
                            int component_id) -> int64_t {
  const int64_t delta = static_cast<int64_t>(ox) +
                        static_cast<int64_t>(oy) * static_cast<int64_t>(span.logic_x) +
                        static_cast<int64_t>(oz) * span.pitch_xy;
  return static_cast<int64_t>(component_id) * carbon_dense_storage_elements(span) + centre + delta;
}

// Map a launch-grid thread (ix, iy, iz) into a buffer-relative owned-cell Idx for the
// span's DataView, mirroring carbon::detail::dense::Span::set_and_validate. The launch
// grid for Internal / Boundary is thinner on z, so the raw thread iz must be shifted back
// onto the owned-cell z axis; the stored offset includes halo_z so reads address the
// haloed buffer row directly. Standard: iz passes through. Internal: skip the lower
// boundary band (owned_z = halo_z + iz). Boundary: the [0, 2*halo_z) thread-z domain folds
// the two halo-thick bands — lower band (iz < halo_z) → owned_z = iz; upper band → owned_z
// lands in the top halo_z owned cells (owned_z = logic_z - 2*halo_z + iz).
CARBON_WARP_HD auto
carbon_dense_set(const CarbonDenseSpan& span,
                 int32_t ix,
                 int32_t iy,
                 int32_t iz) -> CarbonDenseIdx {
  const int32_t hz = span.halo_z;
  int32_t owned_z = iz;
  if (span.data_view == 1) {
    owned_z = hz + iz;
  } else if (span.data_view == 2) {
    owned_z = (iz < hz) ? iz : (span.logic_z - 2 * hz + iz);
  }
  CarbonDenseIdx idx{};
  idx.ix = ix;
  idx.iy = iy;
  idx.iz = owned_z;
  idx.offset = static_cast<int64_t>(hz + owned_z) * span.pitch_xy +
               static_cast<int64_t>(iy) * static_cast<int64_t>(span.logic_x) +
               static_cast<int64_t>(ix);
  return idx;
}

CARBON_WARP_HD auto
carbon_dense_global_idx(const CarbonDenseSpan& span,
                        const CarbonDenseIdx& idx) -> CarbonIndex3 {
  CarbonIndex3 out{};
  out.x = idx.ix;
  out.y = idx.iy;
  // z_offset is measured from the haloed buffer row (see carbon_dense_neighbour_idx_valid,
  // which forms the global z as halo_z + idx.iz + z_offset). idx.iz here is the owned-cell
  // z, so the halo_z term must be added to recover the true global z. Omitting it shifted
  // every global z down by halo_z (e.g. the top owned plane reported global_z - 1), which
  // made the indices boundary masker miss the max-z plane entirely.
  out.z = span.halo_z + idx.iz + span.z_offset;
  return out;
}

CARBON_WARP_HD auto
carbon_dense_partition_read_f32(const CarbonDensePartitionF32& part,
                                const CarbonDenseSpan& span,
                                const CarbonDenseIdx& idx,
                                int component_id) -> float {
  auto* mem = reinterpret_cast<float*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)];
}

CARBON_WARP_HD auto
carbon_dense_partition_read_f64(const CarbonDensePartitionF64& part,
                                const CarbonDenseSpan& span,
                                const CarbonDenseIdx& idx,
                                int component_id) -> double {
  auto* mem = reinterpret_cast<double*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)];
}

CARBON_WARP_HD auto
carbon_dense_partition_read_i32(const CarbonDensePartitionI32& part,
                                const CarbonDenseSpan& span,
                                const CarbonDenseIdx& idx,
                                int component_id) -> int32_t {
  auto* mem = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)];
}

CARBON_WARP_HD auto
carbon_dense_partition_read_i64(const CarbonDensePartitionI64& part,
                                const CarbonDenseSpan& span,
                                const CarbonDenseIdx& idx,
                                int component_id) -> int64_t {
  auto* mem = reinterpret_cast<int64_t*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)];
}

CARBON_WARP_HD void
carbon_dense_partition_write_f32(const CarbonDensePartitionF32& part,
                                 const CarbonDenseSpan& span,
                                 const CarbonDenseIdx& idx,
                                 int component_id,
                                 float value) {
  auto* mem = reinterpret_cast<float*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)] = value;
}

CARBON_WARP_HD void
carbon_dense_partition_write_f64(const CarbonDensePartitionF64& part,
                                 const CarbonDenseSpan& span,
                                 const CarbonDenseIdx& idx,
                                 int component_id,
                                 double value) {
  auto* mem = reinterpret_cast<double*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)] = value;
}

CARBON_WARP_HD void
carbon_dense_partition_write_i32(const CarbonDensePartitionI32& part,
                                 const CarbonDenseSpan& span,
                                 const CarbonDenseIdx& idx,
                                 int component_id,
                                 int32_t value) {
  auto* mem = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)] = value;
}

CARBON_WARP_HD void
carbon_dense_partition_write_i64(const CarbonDensePartitionI64& part,
                                 const CarbonDenseSpan& span,
                                 const CarbonDenseIdx& idx,
                                 int component_id,
                                 int64_t value) {
  auto* mem = reinterpret_cast<int64_t*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)] = value;
}

CARBON_WARP_HD auto
carbon_dense_partition_read_u8(const CarbonDensePartitionU8& part,
                               const CarbonDenseSpan& span,
                               const CarbonDenseIdx& idx,
                               int component_id) -> uint8_t {
  auto* mem = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(part.data_ptr));
  return mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)];
}

CARBON_WARP_HD void
carbon_dense_partition_write_u8(const CarbonDensePartitionU8& part,
                                const CarbonDenseSpan& span,
                                const CarbonDenseIdx& idx,
                                int component_id,
                                uint8_t value) {
  auto* mem = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(part.data_ptr));
  mem[carbon_dense_element_offset(span, idx.offset, 0, 0, 0, component_id)] = value;
}

static constexpr int32_t kCarbonBoundaryOpen = 0;
static constexpr int32_t kCarbonBoundaryPeriodicZ = 1;

CARBON_WARP_HD auto
carbon_dense_neighbour_idx_valid(const CarbonDenseSpan& span,
                                 const CarbonDenseIdx& idx,
                                 int ox,
                                 int oy,
                                 int oz) -> bool {
  // One unsigned compare per axis covers both 0 <= b and b < n (n >= 0).
  const auto in_range = [](int32_t b, int32_t n) {
    return static_cast<uint32_t>(b) < static_cast<uint32_t>(n);
  };
  const int32_t bx = idx.ix + ox;
  const int32_t by = idx.iy + oy;
  const int32_t bz = span.halo_z + idx.iz + oz;
  if (!in_range(bx, span.logic_x) || !in_range(by, span.logic_y) ||
      !in_range(bz, carbon_dense_haloed_z(span))) {
    return false;
  }
  if (!in_range(bz + span.z_offset, span.global_z)) {
    return span.boundary_mode == kCarbonBoundaryPeriodicZ;
  }
  return true;
}

#define CARBON_DEFINE_DENSE_NEIGHBOUR(TypeName, ValueType)                                        \
  CARBON_WARP_HD auto carbon_dense_neighbour_##TypeName(                                          \
      const CarbonDensePartition##TypeName& part, const CarbonDenseSpan& span,                    \
      const CarbonDenseIdx& idx, int ox, int oy, int oz, int component_id)                        \
      -> CarbonNeighbourValue##TypeName {                                                         \
    CarbonNeighbourValue##TypeName out{};                                                         \
    if (!carbon_dense_neighbour_idx_valid(span, idx, ox, oy, oz)) {                               \
      return out;                                                                                 \
    }                                                                                             \
    auto* mem = reinterpret_cast<ValueType*>(static_cast<uintptr_t>(part.data_ptr));              \
    out.value = mem[carbon_dense_element_offset(span, idx.offset, ox, oy, oz, component_id)];     \
    out.valid = 1;                                                                                \
    return out;                                                                                   \
  }                                                                                               \
  CARBON_WARP_HD auto carbon_dense_read_ngh_##TypeName(                                           \
      const CarbonDensePartition##TypeName& part, const CarbonDenseSpan& span,                    \
      const CarbonDenseIdx& idx, int ox, int oy, int oz, int component_id, ValueType alternative) \
      -> ValueType {                                                                              \
    return carbon_neighbour_value_or_##TypeName(                                                  \
        carbon_dense_neighbour_##TypeName(part, span, idx, ox, oy, oz, component_id),             \
        alternative);                                                                             \
  }

CARBON_DEFINE_DENSE_NEIGHBOUR(F32,
                              float)
CARBON_DEFINE_DENSE_NEIGHBOUR(F64,
                              double)
CARBON_DEFINE_DENSE_NEIGHBOUR(I32,
                              int32_t)
CARBON_DEFINE_DENSE_NEIGHBOUR(I64,
                              int64_t)
CARBON_DEFINE_DENSE_NEIGHBOUR(U8,
                              uint8_t)

#undef CARBON_DEFINE_DENSE_NEIGHBOUR

}  // namespace carbon_warp
