#pragma once

#include "carbonpy/warp_block.h"
#include "carbonpy/warp_dense.h"
#include "carbonpy/warp_mgrid.h"

namespace carbon_warp {
namespace ops {

CARBON_WARP_HD auto
read(const CarbonMgridPartitionF32& part,
     const CarbonBlockSpan& own_span,
     const CarbonBlockIdx& idx,
     int component_id) -> float {
  return carbon_mgrid_parent_read_f32(part, own_span, idx.block_idx, idx.x, idx.y, idx.z,
                                      component_id);
}

CARBON_WARP_HD auto
read(const CarbonMgridPartitionF64& part,
     const CarbonBlockSpan& own_span,
     const CarbonBlockIdx& idx,
     int component_id) -> double {
  return carbon_mgrid_parent_read_f64(part, own_span, idx.block_idx, idx.x, idx.y, idx.z,
                                      component_id);
}

CARBON_WARP_HD auto
read(const CarbonMgridPartitionI32& part,
     const CarbonBlockSpan& own_span,
     const CarbonBlockIdx& idx,
     int component_id) -> int32_t {
  return carbon_mgrid_parent_read_i32(part, own_span, idx.block_idx, idx.x, idx.y, idx.z,
                                      component_id);
}

CARBON_WARP_HD auto
read(const CarbonMgridPartitionI64& part,
     const CarbonBlockSpan& own_span,
     const CarbonBlockIdx& idx,
     int component_id) -> int64_t {
  return carbon_mgrid_parent_read_i64(part, own_span, idx.block_idx, idx.x, idx.y, idx.z,
                                      component_id);
}

CARBON_WARP_HD auto
read(const CarbonMgridPartitionU8& part,
     const CarbonBlockSpan& own_span,
     const CarbonBlockIdx& idx,
     int component_id) -> uint8_t {
  return carbon_mgrid_parent_read_u8(part, own_span, idx.block_idx, idx.x, idx.y, idx.z,
                                     component_id);
}

CARBON_WARP_HD auto
read_child(const CarbonMgridPartitionF32& part,
           const CarbonBlockIdx& idx,
           int ox,
           int oy,
           int oz,
           int component_id) -> float {
  return carbon_mgrid_child_read_f32(part, idx.block_idx, idx.x, idx.y, idx.z, ox, oy, oz,
                                     component_id);
}

CARBON_WARP_HD auto
read_child(const CarbonMgridPartitionF64& part,
           const CarbonBlockIdx& idx,
           int ox,
           int oy,
           int oz,
           int component_id) -> double {
  return carbon_mgrid_child_read_f64(part, idx.block_idx, idx.x, idx.y, idx.z, ox, oy, oz,
                                     component_id);
}

CARBON_WARP_HD auto
read_child(const CarbonMgridPartitionI32& part,
           const CarbonBlockIdx& idx,
           int ox,
           int oy,
           int oz,
           int component_id) -> int32_t {
  return carbon_mgrid_child_read_i32(part, idx.block_idx, idx.x, idx.y, idx.z, ox, oy, oz,
                                     component_id);
}

CARBON_WARP_HD auto
read_child(const CarbonMgridPartitionI64& part,
           const CarbonBlockIdx& idx,
           int ox,
           int oy,
           int oz,
           int component_id) -> int64_t {
  return carbon_mgrid_child_read_i64(part, idx.block_idx, idx.x, idx.y, idx.z, ox, oy, oz,
                                     component_id);
}

CARBON_WARP_HD auto
read_child(const CarbonMgridPartitionU8& part,
           const CarbonBlockIdx& idx,
           int ox,
           int oy,
           int oz,
           int component_id) -> uint8_t {
  return carbon_mgrid_child_read_u8(part, idx.block_idx, idx.x, idx.y, idx.z, ox, oy, oz,
                                    component_id);
}

CARBON_WARP_HD auto
set(const CarbonDenseSpan& span,
    int64_t ix,
    int64_t iy,
    int64_t iz) -> CarbonDenseIdx {
  return carbon_dense_set(span, ix, iy, iz);
}

CARBON_WARP_HD auto
set(const CarbonBlockSpan& span,
    uint32_t iter_idx,
    int x,
    int y,
    int z) -> CarbonBlockIdx {
  return carbon_block_set(span, iter_idx, x, y, z);
}

CARBON_WARP_HD auto
is_valid(const CarbonBlockSpan& span,
         const CarbonBlockIdx& idx) -> bool {
  return carbon_block_idx_is_valid(span, idx);
}

CARBON_WARP_HD auto
global_idx(const CarbonDenseSpan& span,
           const CarbonDenseIdx& idx) -> CarbonIndex3 {
  return carbon_dense_global_idx(span, idx);
}

CARBON_WARP_HD auto
global_idx(const CarbonBlockSpan& span,
           const CarbonBlockIdx& idx) -> CarbonIndex3 {
  CarbonIndex3 out{};
  out.x = carbon_block_global_x(span, idx.block_idx, idx.x, idx.y, idx.z);
  out.y = carbon_block_global_y(span, idx.block_idx, idx.x, idx.y, idx.z);
  out.z = carbon_block_global_z(span, idx.block_idx, idx.x, idx.y, idx.z);
  return out;
}

// Neon parity: global-coordinate getters return int32 (Neon's Index_3d
// components are int), so `wp.vec3i(get_x, get_y, get_z)` type-checks in the
// XLB masker helpers. The backing CarbonIndex3 stays int64 for POD layout.
CARBON_WARP_HD auto
get_x(const CarbonIndex3& idx) -> int32_t {
  return static_cast<int32_t>(carbon_index3_get_x(idx));
}

CARBON_WARP_HD auto
get_y(const CarbonIndex3& idx) -> int32_t {
  return static_cast<int32_t>(carbon_index3_get_y(idx));
}

CARBON_WARP_HD auto
get_z(const CarbonIndex3& idx) -> int32_t {
  return static_cast<int32_t>(carbon_index3_get_z(idx));
}

CARBON_WARP_HD auto
read(const CarbonDensePartitionF32& part,
     const CarbonDenseSpan& span,
     const CarbonDenseIdx& idx,
     int component_id) -> float {
  return carbon_dense_partition_read_f32(part, span, idx, component_id);
}

CARBON_WARP_HD auto
read(const CarbonDensePartitionF64& part,
     const CarbonDenseSpan& span,
     const CarbonDenseIdx& idx,
     int component_id) -> double {
  return carbon_dense_partition_read_f64(part, span, idx, component_id);
}

CARBON_WARP_HD auto
read(const CarbonDensePartitionI32& part,
     const CarbonDenseSpan& span,
     const CarbonDenseIdx& idx,
     int component_id) -> int32_t {
  return carbon_dense_partition_read_i32(part, span, idx, component_id);
}

CARBON_WARP_HD auto
read(const CarbonDensePartitionI64& part,
     const CarbonDenseSpan& span,
     const CarbonDenseIdx& idx,
     int component_id) -> int64_t {
  return carbon_dense_partition_read_i64(part, span, idx, component_id);
}

CARBON_WARP_HD void
write(const CarbonDensePartitionF32& part,
      const CarbonDenseSpan& span,
      const CarbonDenseIdx& idx,
      int component_id,
      float value) {
  carbon_dense_partition_write_f32(part, span, idx, component_id, value);
}

CARBON_WARP_HD void
write(const CarbonDensePartitionF64& part,
      const CarbonDenseSpan& span,
      const CarbonDenseIdx& idx,
      int component_id,
      double value) {
  carbon_dense_partition_write_f64(part, span, idx, component_id, value);
}

CARBON_WARP_HD void
write(const CarbonDensePartitionI32& part,
      const CarbonDenseSpan& span,
      const CarbonDenseIdx& idx,
      int component_id,
      int32_t value) {
  carbon_dense_partition_write_i32(part, span, idx, component_id, value);
}

CARBON_WARP_HD void
write(const CarbonDensePartitionI64& part,
      const CarbonDenseSpan& span,
      const CarbonDenseIdx& idx,
      int component_id,
      int64_t value) {
  carbon_dense_partition_write_i64(part, span, idx, component_id, value);
}

CARBON_WARP_HD auto
read(const CarbonDensePartitionU8& part,
     const CarbonDenseSpan& span,
     const CarbonDenseIdx& idx,
     int component_id) -> uint8_t {
  return carbon_dense_partition_read_u8(part, span, idx, component_id);
}

CARBON_WARP_HD void
write(const CarbonDensePartitionU8& part,
      const CarbonDenseSpan& span,
      const CarbonDenseIdx& idx,
      int component_id,
      uint8_t value) {
  carbon_dense_partition_write_u8(part, span, idx, component_id, value);
}

CARBON_WARP_HD auto
read(const CarbonBlockPartitionF32& part,
     const CarbonBlockSpan& span,
     const CarbonBlockIdx& idx,
     int component_id) -> float {
  return carbon_block_partition_read_f32(part, span, idx, component_id);
}

CARBON_WARP_HD auto
read(const CarbonBlockPartitionF64& part,
     const CarbonBlockSpan& span,
     const CarbonBlockIdx& idx,
     int component_id) -> double {
  return carbon_block_partition_read_f64(part, span, idx, component_id);
}

CARBON_WARP_HD auto
read(const CarbonBlockPartitionI32& part,
     const CarbonBlockSpan& span,
     const CarbonBlockIdx& idx,
     int component_id) -> int32_t {
  return carbon_block_partition_read_i32(part, span, idx, component_id);
}

CARBON_WARP_HD auto
read(const CarbonBlockPartitionI64& part,
     const CarbonBlockSpan& span,
     const CarbonBlockIdx& idx,
     int component_id) -> int64_t {
  return carbon_block_partition_read_i64(part, span, idx, component_id);
}

CARBON_WARP_HD auto
read(const CarbonBlockPartitionU8& part,
     const CarbonBlockSpan& span,
     const CarbonBlockIdx& idx,
     int component_id) -> uint8_t {
  return carbon_block_partition_read_u8(part, span, idx, component_id);
}

CARBON_WARP_HD void
write(const CarbonBlockPartitionF32& part,
      const CarbonBlockSpan& span,
      const CarbonBlockIdx& idx,
      int component_id,
      float value) {
  carbon_block_partition_write_f32(part, span, idx, component_id, value);
}

CARBON_WARP_HD void
write(const CarbonBlockPartitionF64& part,
      const CarbonBlockSpan& span,
      const CarbonBlockIdx& idx,
      int component_id,
      double value) {
  carbon_block_partition_write_f64(part, span, idx, component_id, value);
}

CARBON_WARP_HD void
write(const CarbonBlockPartitionI32& part,
      const CarbonBlockSpan& span,
      const CarbonBlockIdx& idx,
      int component_id,
      int32_t value) {
  carbon_block_partition_write_i32(part, span, idx, component_id, value);
}

CARBON_WARP_HD void
write(const CarbonBlockPartitionI64& part,
      const CarbonBlockSpan& span,
      const CarbonBlockIdx& idx,
      int component_id,
      int64_t value) {
  carbon_block_partition_write_i64(part, span, idx, component_id, value);
}

CARBON_WARP_HD void
write(const CarbonBlockPartitionU8& part,
      const CarbonBlockSpan& span,
      const CarbonBlockIdx& idx,
      int component_id,
      uint8_t value) {
  carbon_block_partition_write_u8(part, span, idx, component_id, value);
}

#define CARBON_WARP_NEIGHBOUR_DENSE(TypeName, ValueType)                                        \
  CARBON_WARP_HD auto neighbour(const CarbonDensePartition##TypeName& part,                     \
                                const CarbonDenseSpan& span, const CarbonDenseIdx& idx, int ox, \
                                int oy, int oz, int component_id)                               \
      -> CarbonNeighbourValue##TypeName {                                                       \
    return carbon_dense_neighbour_##TypeName(part, span, idx, ox, oy, oz, component_id);        \
  }                                                                                             \
  CARBON_WARP_HD auto read_ngh(const CarbonDensePartition##TypeName& part,                      \
                               const CarbonDenseSpan& span, const CarbonDenseIdx& idx, int ox,  \
                               int oy, int oz, int component_id, ValueType alternative)         \
      -> ValueType {                                                                            \
    return carbon_dense_read_ngh_##TypeName(part, span, idx, ox, oy, oz, component_id,          \
                                            alternative);                                       \
  }                                                                                             \
  CARBON_WARP_HD auto value_or(const CarbonNeighbourValue##TypeName& nv, ValueType alternative) \
      -> ValueType {                                                                            \
    return carbon_neighbour_value_or_##TypeName(nv, alternative);                               \
  }                                                                                             \
  CARBON_WARP_HD auto value(const CarbonNeighbourValue##TypeName& nv) -> ValueType {            \
    return carbon_neighbour_value_##TypeName(nv);                                               \
  }                                                                                             \
  CARBON_WARP_HD auto valid(const CarbonNeighbourValue##TypeName& nv) -> bool {                 \
    return carbon_neighbour_valid_##TypeName(nv);                                               \
  }

CARBON_WARP_NEIGHBOUR_DENSE(F32,
                            float)
CARBON_WARP_NEIGHBOUR_DENSE(F64,
                            double)
CARBON_WARP_NEIGHBOUR_DENSE(I32,
                            int32_t)
CARBON_WARP_NEIGHBOUR_DENSE(I64,
                            int64_t)
CARBON_WARP_NEIGHBOUR_DENSE(U8,
                            uint8_t)

#undef CARBON_WARP_NEIGHBOUR_DENSE

// Spanless dense overloads (Neon parity): address memory from the span embedded in the
// partition, so kernels call read/write/set/global_idx/neighbour/read_ngh with the
// partition alone. Each forwards to the span-carrying overload above via part.span.
#define CARBON_WARP_DENSE_SPANLESS(TypeName, ValueType)                                            \
  CARBON_WARP_HD auto set(const CarbonDensePartition##TypeName& part, int64_t ix, int64_t iy,      \
                          int64_t iz) -> CarbonDenseIdx {                                          \
    return set(part.span, ix, iy, iz);                                                             \
  }                                                                                                \
  CARBON_WARP_HD auto global_idx(const CarbonDensePartition##TypeName& part,                       \
                                 const CarbonDenseIdx& idx) -> CarbonIndex3 {                      \
    return global_idx(part.span, idx);                                                             \
  }                                                                                                \
  CARBON_WARP_HD auto read(const CarbonDensePartition##TypeName& part, const CarbonDenseIdx& idx,  \
                           int component_id) -> ValueType {                                        \
    return read(part, part.span, idx, component_id);                                               \
  }                                                                                                \
  CARBON_WARP_HD void write(const CarbonDensePartition##TypeName& part, const CarbonDenseIdx& idx, \
                            int component_id, ValueType value) {                                   \
    write(part, part.span, idx, component_id, value);                                              \
  }                                                                                                \
  CARBON_WARP_HD auto neighbour(const CarbonDensePartition##TypeName& part,                        \
                                const CarbonDenseIdx& idx, int ox, int oy, int oz,                 \
                                int component_id) -> CarbonNeighbourValue##TypeName {              \
    return neighbour(part, part.span, idx, ox, oy, oz, component_id);                              \
  }                                                                                                \
  CARBON_WARP_HD auto read_ngh(const CarbonDensePartition##TypeName& part,                         \
                               const CarbonDenseIdx& idx, int ox, int oy, int oz,                  \
                               int component_id, ValueType alternative) -> ValueType {             \
    return read_ngh(part, part.span, idx, ox, oy, oz, component_id, alternative);                  \
  }

CARBON_WARP_DENSE_SPANLESS(F32,
                           float)
CARBON_WARP_DENSE_SPANLESS(F64,
                           double)
CARBON_WARP_DENSE_SPANLESS(I32,
                           int32_t)
CARBON_WARP_DENSE_SPANLESS(I64,
                           int64_t)
CARBON_WARP_DENSE_SPANLESS(U8,
                           uint8_t)

#undef CARBON_WARP_DENSE_SPANLESS

// Neon-parity offset helper: pack a stencil direction (dx, dy, dz) into a CarbonIndex3
// consumed by the offset form of read_ngh below. Mirrors Neon's wp.neon_ngh_idx.
CARBON_WARP_HD auto
ngh_idx(int8_t dx,
        int8_t dy,
        int8_t dz) -> CarbonIndex3 {
  CarbonIndex3 o{};
  o.x = static_cast<int64_t>(dx);
  o.y = static_cast<int64_t>(dy);
  o.z = static_cast<int64_t>(dz);
  return o;
}

// read_ngh taking a packed offset + trailing is_valid (Neon's wp.neon_read_ngh shape).
#define CARBON_WARP_DENSE_READ_NGH_OFFSET(TypeName, ValueType)                          \
  CARBON_WARP_HD auto read_ngh(const CarbonDensePartition##TypeName& part,              \
                               const CarbonDenseIdx& idx, const CarbonIndex3& ngh,      \
                               int component_id, ValueType alternative, bool& is_valid) \
      -> ValueType {                                                                    \
    const auto nv = carbon_dense_neighbour_##TypeName(                                  \
        part, part.span, idx, static_cast<int>(ngh.x), static_cast<int>(ngh.y),         \
        static_cast<int>(ngh.z), component_id);                                         \
    is_valid = carbon_neighbour_valid_##TypeName(nv);                                   \
    return carbon_neighbour_value_or_##TypeName(nv, alternative);                       \
  }

CARBON_WARP_DENSE_READ_NGH_OFFSET(F32,
                                  float)
CARBON_WARP_DENSE_READ_NGH_OFFSET(F64,
                                  double)
CARBON_WARP_DENSE_READ_NGH_OFFSET(I32,
                                  int32_t)
CARBON_WARP_DENSE_READ_NGH_OFFSET(I64,
                                  int64_t)
CARBON_WARP_DENSE_READ_NGH_OFFSET(U8,
                                  uint8_t)

#undef CARBON_WARP_DENSE_READ_NGH_OFFSET

#define CARBON_WARP_NEIGHBOUR_BLOCK(TypeName, ValueType)                                        \
  CARBON_WARP_HD auto neighbour(const CarbonBlockPartition##TypeName& part,                     \
                                const CarbonBlockSpan& span, const CarbonBlockIdx& idx, int ox, \
                                int oy, int oz, int component_id)                               \
      -> CarbonNeighbourValue##TypeName {                                                       \
    return carbon_block_neighbour_##TypeName(part, span, idx, ox, oy, oz, component_id);        \
  }                                                                                             \
  CARBON_WARP_HD auto read_ngh(const CarbonBlockPartition##TypeName& part,                      \
                               const CarbonBlockSpan& span, const CarbonBlockIdx& idx, int ox,  \
                               int oy, int oz, int component_id, ValueType alternative)         \
      -> ValueType {                                                                            \
    return carbon_block_read_ngh_##TypeName(part, span, idx, ox, oy, oz, component_id,          \
                                            alternative);                                       \
  }

CARBON_WARP_NEIGHBOUR_BLOCK(F32,
                            float)
CARBON_WARP_NEIGHBOUR_BLOCK(F64,
                            double)
CARBON_WARP_NEIGHBOUR_BLOCK(I32,
                            int32_t)
CARBON_WARP_NEIGHBOUR_BLOCK(I64,
                            int64_t)
CARBON_WARP_NEIGHBOUR_BLOCK(U8,
                            uint8_t)

#undef CARBON_WARP_NEIGHBOUR_BLOCK

// Spanless Block overloads: the partition embeds its GPU's Standard-view span.
#define CARBON_WARP_BLOCK_SPANLESS(TypeName, ValueType)                                            \
  CARBON_WARP_HD auto global_idx(const CarbonBlockPartition##TypeName& part,                       \
                                 const CarbonBlockIdx& idx) -> CarbonIndex3 {                      \
    return global_idx(part.span, idx);                                                             \
  }                                                                                                \
  CARBON_WARP_HD auto is_valid(const CarbonBlockPartition##TypeName& part,                         \
                               const CarbonBlockIdx& idx) -> bool {                                \
    return carbon_block_idx_is_valid(part.span, idx);                                              \
  }                                                                                                \
  CARBON_WARP_HD auto read(const CarbonBlockPartition##TypeName& part, const CarbonBlockIdx& idx,  \
                           int component_id) -> ValueType {                                        \
    return read(part, part.span, idx, component_id);                                               \
  }                                                                                                \
  CARBON_WARP_HD void write(const CarbonBlockPartition##TypeName& part, const CarbonBlockIdx& idx, \
                            int component_id, ValueType value) {                                   \
    write(part, part.span, idx, component_id, value);                                              \
  }                                                                                                \
  CARBON_WARP_HD auto neighbour(const CarbonBlockPartition##TypeName& part,                        \
                                const CarbonBlockIdx& idx, int ox, int oy, int oz,                 \
                                int component_id) -> CarbonNeighbourValue##TypeName {              \
    return carbon_block_neighbour_##TypeName(part, part.span, idx, ox, oy, oz, component_id);      \
  }                                                                                                \
  CARBON_WARP_HD auto read_ngh(const CarbonBlockPartition##TypeName& part,                         \
                               const CarbonBlockIdx& idx, int ox, int oy, int oz,                  \
                               int component_id, ValueType alternative) -> ValueType {             \
    return carbon_block_read_ngh_##TypeName(part, part.span, idx, ox, oy, oz, component_id,        \
                                            alternative);                                          \
  }                                                                                                \
  CARBON_WARP_HD auto read_ngh(const CarbonBlockPartition##TypeName& part,                         \
                               const CarbonBlockIdx& idx, const CarbonIndex3& ngh,                 \
                               int component_id, ValueType alternative, bool& is_valid)            \
      -> ValueType {                                                                               \
    const auto nv = carbon_block_neighbour_##TypeName(                                             \
        part, part.span, idx, static_cast<int>(ngh.x), static_cast<int>(ngh.y),                    \
        static_cast<int>(ngh.z), component_id);                                                    \
    is_valid = carbon_neighbour_valid_##TypeName(nv);                                              \
    return carbon_neighbour_value_or_##TypeName(nv, alternative);                                  \
  }

CARBON_WARP_BLOCK_SPANLESS(F32,
                           float)
CARBON_WARP_BLOCK_SPANLESS(F64,
                           double)
CARBON_WARP_BLOCK_SPANLESS(I32,
                           int32_t)
CARBON_WARP_BLOCK_SPANLESS(I64,
                           int64_t)
CARBON_WARP_BLOCK_SPANLESS(U8,
                           uint8_t)

#undef CARBON_WARP_BLOCK_SPANLESS

#define CARBON_WARP_NEIGHBOUR_MGRID(TypeName, ValueType)                                        \
  CARBON_WARP_HD auto neighbour(const CarbonMgridPartition##TypeName& part,                     \
                                const CarbonBlockSpan& span, const CarbonBlockIdx& idx, int ox, \
                                int oy, int oz, int component_id)                               \
      -> CarbonNeighbourValue##TypeName {                                                       \
    return carbon_mgrid_neighbour_##TypeName(part, span, idx, ox, oy, oz, component_id);        \
  }                                                                                             \
  CARBON_WARP_HD auto read_ngh(const CarbonMgridPartition##TypeName& part,                      \
                               const CarbonBlockSpan& span, const CarbonBlockIdx& idx, int ox,  \
                               int oy, int oz, int component_id, ValueType alternative)         \
      -> ValueType {                                                                            \
    return carbon_mgrid_read_ngh_##TypeName(part, span, idx, ox, oy, oz, component_id,          \
                                            alternative);                                       \
  }

CARBON_WARP_NEIGHBOUR_MGRID(F32,
                            float)
CARBON_WARP_NEIGHBOUR_MGRID(F64,
                            double)
CARBON_WARP_NEIGHBOUR_MGRID(I32,
                            int32_t)
CARBON_WARP_NEIGHBOUR_MGRID(I64,
                            int64_t)
CARBON_WARP_NEIGHBOUR_MGRID(U8,
                            uint8_t)

#undef CARBON_WARP_NEIGHBOUR_MGRID

// Spanless mgrid own-level overloads (Neon parity): the fat cross partition embeds its
// own-level span, so kernels call set/global_idx/read/write/neighbour/read_ngh with the
// partition alone. Each forwards to the span-carrying own-level op via part.own_span.
// (The 3-arg read(part, span, idx, c) overload above stays the *parent* read.)
#define CARBON_WARP_MGRID_SPANLESS(TypeName, ValueType)                                            \
  CARBON_WARP_HD auto set(const CarbonMgridPartition##TypeName& part, uint32_t iter_idx, int x,    \
                          int y, int z) -> CarbonBlockIdx {                                        \
    return carbon_block_set(part.own_span, iter_idx, x, y, z);                                     \
  }                                                                                                \
  CARBON_WARP_HD auto global_idx(const CarbonMgridPartition##TypeName& part,                       \
                                 const CarbonBlockIdx& idx) -> CarbonIndex3 {                      \
    CarbonIndex3 g = global_idx(part.own_span, idx);                                               \
    g.x *= part.level_scale;                                                                       \
    g.y *= part.level_scale;                                                                       \
    g.z *= part.level_scale;                                                                       \
    return g;                                                                                      \
  }                                                                                                \
  CARBON_WARP_HD auto read(const CarbonMgridPartition##TypeName& part, const CarbonBlockIdx& idx,  \
                           int component_id) -> ValueType {                                        \
    return carbon_mgrid_own_read_##TypeName(part, part.own_span, idx.block_idx, idx.x, idx.y,      \
                                            idx.z, component_id);                                  \
  }                                                                                                \
  CARBON_WARP_HD auto read_parent(const CarbonMgridPartition##TypeName& part,                      \
                                  const CarbonBlockIdx& idx, int component_id) -> ValueType {      \
    return read(part, part.own_span, idx, component_id);                                           \
  }                                                                                                \
  CARBON_WARP_HD void write(const CarbonMgridPartition##TypeName& part, const CarbonBlockIdx& idx, \
                            int component_id, ValueType value) {                                   \
    carbon_mgrid_own_write_##TypeName(part, part.own_span, idx.block_idx, idx.x, idx.y, idx.z,     \
                                      component_id, value);                                        \
  }                                                                                                \
  CARBON_WARP_HD auto neighbour(const CarbonMgridPartition##TypeName& part,                        \
                                const CarbonBlockIdx& idx, int ox, int oy, int oz,                 \
                                int component_id) -> CarbonNeighbourValue##TypeName {              \
    return carbon_mgrid_neighbour_##TypeName(part, part.own_span, idx, ox, oy, oz, component_id);  \
  }                                                                                                \
  CARBON_WARP_HD auto read_ngh(const CarbonMgridPartition##TypeName& part,                         \
                               const CarbonBlockIdx& idx, int ox, int oy, int oz,                  \
                               int component_id, ValueType alternative) -> ValueType {             \
    return carbon_mgrid_read_ngh_##TypeName(part, part.own_span, idx, ox, oy, oz, component_id,    \
                                            alternative);                                          \
  }                                                                                                \
  /* Offset form (Neon wp.neon_read_ngh shape): packed dir + trailing is_valid out-ref, \
     wired to own-level neighbour validity so multires stream steps can branch on it. */          \
  CARBON_WARP_HD auto read_ngh(const CarbonMgridPartition##TypeName& part,                         \
                               const CarbonBlockIdx& idx, const CarbonIndex3& ngh,                 \
                               int component_id, ValueType alternative, bool& is_valid)            \
      -> ValueType {                                                                               \
    const auto nv = carbon_mgrid_neighbour_##TypeName(                                             \
        part, part.own_span, idx, static_cast<int>(ngh.x), static_cast<int>(ngh.y),                \
        static_cast<int>(ngh.z), component_id);                                                    \
    is_valid = carbon_neighbour_valid_##TypeName(nv);                                              \
    return carbon_neighbour_value_or_##TypeName(nv, alternative);                                  \
  }

CARBON_WARP_MGRID_SPANLESS(F32,
                           float)
CARBON_WARP_MGRID_SPANLESS(F64,
                           double)
CARBON_WARP_MGRID_SPANLESS(I32,
                           int32_t)
CARBON_WARP_MGRID_SPANLESS(I64,
                           int64_t)
CARBON_WARP_MGRID_SPANLESS(U8,
                           uint8_t)

#undef CARBON_WARP_MGRID_SPANLESS

// Multires LBM builtins (Neon parity). has_child / has_parent take a CarbonBlockIdx (the
// spanless own-level index); has_finer_ngh / lbm_read_coarser_ngh / mres_lbm_store_op take a
// packed CarbonIndex3 direction (from ngh_idx). These are the wp.neon_* multires surface.
#define CARBON_WARP_MGRID_LBM(TypeName, ValueType)                                                 \
  CARBON_WARP_HD auto has_child(const CarbonMgridPartition##TypeName& part,                        \
                                const CarbonBlockIdx& idx) -> bool {                               \
    return carbon_mgrid_has_child_idx(part, idx);                                                  \
  }                                                                                                \
  CARBON_WARP_HD auto has_parent(const CarbonMgridPartition##TypeName& part,                       \
                                 const CarbonBlockIdx& idx) -> bool {                              \
    return carbon_mgrid_has_parent_idx(part, idx);                                                 \
  }                                                                                                \
  CARBON_WARP_HD auto has_finer_ngh(const CarbonMgridPartition##TypeName& part,                    \
                                    const CarbonBlockIdx& idx, const CarbonIndex3& ngh) -> bool {  \
    return carbon_mgrid_has_finer_ngh(part, idx, static_cast<int>(ngh.x), static_cast<int>(ngh.y), \
                                      static_cast<int>(ngh.z));                                    \
  }                                                                                                \
  CARBON_WARP_HD auto lbm_read_coarser_ngh(                                                        \
      const CarbonMgridPartition##TypeName& part, const CarbonBlockIdx& idx,                       \
      const CarbonIndex3& ngh, int card, ValueType alternative, bool& valid) -> ValueType {        \
    return carbon_mgrid_lbm_read_coarser_ngh_##TypeName(part, idx, ngh, card, alternative, valid); \
  }                                                                                                \
  CARBON_WARP_HD void mres_lbm_store_op(const CarbonMgridPartition##TypeName& part,                \
                                        const CarbonBlockIdx& idx, int card,                       \
                                        const CarbonIndex3& ngh, ValueType value) {                \
    carbon_mgrid_mres_lbm_store_op_##TypeName(part, idx, card, ngh, value);                        \
  }

CARBON_WARP_MGRID_LBM(F32,
                      float)
CARBON_WARP_MGRID_LBM(F64,
                      double)
CARBON_WARP_MGRID_LBM(I32,
                      int32_t)
CARBON_WARP_MGRID_LBM(I64,
                      int64_t)

#undef CARBON_WARP_MGRID_LBM

// External-ABI thread indexing: reproduce Warp's launch_coord (last dim fastest)
// from a flat 1-D CUDA launch. Padding threads beyond the span size are inactive.
#if defined(__CUDA_ARCH__)
CARBON_WARP_HD auto
thread_coords(const CarbonDenseSpan& span,
              int32_t& ix,
              int32_t& iy,
              int32_t& iz) -> bool {
  const uint64_t i = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                     static_cast<uint64_t>(threadIdx.x);
  const uint64_t nx = static_cast<uint64_t>(span.ext_x);
  const uint64_t ny = static_cast<uint64_t>(span.ext_y);
  const uint64_t nz = static_cast<uint64_t>(span.ext_z);
  const uint64_t size = nx * ny * nz;
  if (i >= size) {
    ix = iy = iz = 0;
    return false;
  }
  iz = static_cast<int32_t>(i % nz);
  iy = static_cast<int32_t>((i / nz) % ny);
  ix = static_cast<int32_t>(i / (ny * nz));
  return true;
}

CARBON_WARP_HD auto
thread_coords(const CarbonBlockSpan& span,
              int32_t& it,
              int32_t& x,
              int32_t& y,
              int32_t& z) -> bool {
  const uint64_t i = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                     static_cast<uint64_t>(threadIdx.x);
  const uint64_t n_blocks = static_cast<uint64_t>(span.iter_block_count);
  const uint64_t mx = static_cast<uint64_t>(span.mem_x);
  const uint64_t my = static_cast<uint64_t>(span.mem_y);
  const uint64_t mz = static_cast<uint64_t>(span.mem_z);
  const uint64_t size = n_blocks * mx * my * mz;
  if (i >= size) {
    it = x = y = z = 0;
    return false;
  }
  z = static_cast<int32_t>(i % mz);
  y = static_cast<int32_t>((i / mz) % my);
  x = static_cast<int32_t>((i / (mz * my)) % mx);
  it = static_cast<int32_t>(i / (mz * my * mx));
  return true;
}

// Capture kernels never expose their thread coordinates, so walk x fastest to match
// the x-fastest field layout; z-fastest (thread_coords) leaves warps uncoalesced.
CARBON_WARP_HD auto
set_from_thread(const CarbonDenseSpan& span,
                bool& active) -> CarbonDenseIdx {
  const uint64_t i = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                     static_cast<uint64_t>(threadIdx.x);
  const uint64_t nx = static_cast<uint64_t>(span.ext_x);
  const uint64_t ny = static_cast<uint64_t>(span.ext_y);
  const uint64_t nz = static_cast<uint64_t>(span.ext_z);
  active = i < nx * ny * nz;
  if (!active) {
    return CarbonDenseIdx{};
  }
  return carbon_dense_set(span, static_cast<int64_t>(i % nx), static_cast<int64_t>((i / nx) % ny),
                          static_cast<int64_t>(i / (nx * ny)));
}

CARBON_WARP_HD auto
set_from_thread(const CarbonBlockSpan& span,
                bool& active) -> CarbonBlockIdx {
  int32_t it = 0, x = 0, y = 0, z = 0;
  if (!thread_coords(span, it, x, y, z)) {
    active = false;
    return CarbonBlockIdx{};
  }
  CarbonBlockIdx idx = carbon_block_set(span, static_cast<uint32_t>(it), x, y, z);
  active = carbon_block_idx_is_valid(span, idx);
  return idx;
}
#endif  // __CUDA_ARCH__

}  // namespace ops
}  // namespace carbon_warp
