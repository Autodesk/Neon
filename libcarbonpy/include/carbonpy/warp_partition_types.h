#pragma once

// The transport PODs shared by libcarbonpy (host, C ABI) and Warp-compiled kernels (device).
// libcarbonpy fills them; Python mirrors them in py/carbon/warp_types.py and Warp passes
// them to kernels as byte snapshots. carbonpy.h aliases them into the global namespace.

#include "carbonpy/warp_common.h"

namespace carbon_warp {

/** Dense span for one (GPU, data view). @c ext_* is the view's launch extent. Per-axis fields
 * are int32 like carbon::detail::dense::dense_index_t; only the memory pitch is int64. */
struct CarbonDenseSpan {
  int32_t ext_x;
  int32_t ext_y;
  int32_t ext_z;
  int32_t logic_x;
  int32_t logic_y;
  int32_t logic_z;
  int64_t pitch_xy;
  int32_t z_offset;
  int32_t halo_x;
  int32_t halo_y;
  int32_t halo_z;
  int32_t global_x;
  int32_t global_y;
  int32_t global_z;
  int32_t boundary_mode;
  int32_t data_view;
  CARBON_WARP_POD_CTOR(CarbonDenseSpan)
};

/** Block span (StaticBlock<8,8,8>) for one (GPU, data view). */
struct CarbonBlockSpan {
  uint64_t bitmask_ptr;
  uint64_t connectivity_ptr;
  uint64_t origins_ptr;
  uint32_t block_count;
  uint32_t n_internal;
  uint32_t iter_block_count;
  /** Storage index of the view's first block: @c n_internal for Boundary, else 0. */
  uint32_t iter_block_offset;
  int32_t mem_x;
  int32_t mem_y;
  int32_t mem_z;
  CARBON_WARP_POD_CTOR(CarbonBlockSpan)
};

/** Verbatim layout of carbon::Dense::Idx in SubGrid lane tables: buffer-relative cell plus
 * its component-0 element offset. CarbonDenseIdx uses owned-relative iz; this entry does not. */
struct CarbonDenseLaneEntry {
  int32_t x;
  int32_t y;
  int32_t z;
  int64_t offset;
  CARBON_WARP_POD_CTOR(CarbonDenseLaneEntry)
};

/** Span of a carbon::SubGrid<Dense> for one (GPU, data view). The lane table holds
 * CarbonDenseLaneEntry / carbon::Dense::Idx entries on the device. */
struct CarbonSubDenseSpan {
  uint64_t table_ptr;
  int64_t lane_offset;
  int64_t lane_count;
  int64_t halo_z;
  CARBON_WARP_POD_CTOR(CarbonSubDenseSpan)
};

// One struct per field dtype: the layouts are identical, the distinct types let Warp
// resolve partition methods by value type. The C ABI uses the F32 variant type-erased.
#define CARBON_WARP_DTYPE_FAMILY(Family, Fields) \
  struct Family##F32 {                           \
    Fields                                       \
    CARBON_WARP_POD_CTOR(Family##F32)            \
  };                                             \
  struct Family##F64 {                           \
    Fields                                       \
    CARBON_WARP_POD_CTOR(Family##F64)            \
  };                                             \
  struct Family##I32 {                           \
    Fields                                       \
    CARBON_WARP_POD_CTOR(Family##I32)            \
  };                                             \
  struct Family##I64 {                           \
    Fields                                       \
    CARBON_WARP_POD_CTOR(Family##I64)            \
  };                                             \
  struct Family##U8 {                            \
    Fields                                       \
    CARBON_WARP_POD_CTOR(Family##U8)             \
  };                                             \
  using Family = Family##F32;

// The embedded span lets partition methods address memory from the partition alone.
CARBON_WARP_DTYPE_FAMILY(CarbonDensePartition,
                         uint64_t data_ptr;
                         CarbonDenseSpan span;)

// The embedded span is the GPU's Standard-view span.
CARBON_WARP_DTYPE_FAMILY(CarbonBlockPartition,
                         uint64_t data_ptr;
                         int32_t components;
                         CarbonBlockSpan span;)

/** mGrid cross-level partition (StaticBlock<8,8,8> octree). @c level_scale is
 * @c ref_factor^level: @c global_idx scales level-local voxel coordinates by it into
 * finest-level coordinates (the Neon convention). */
CARBON_WARP_DTYPE_FAMILY(CarbonMgridPartition,
                         uint64_t data_ptr;
                         int32_t ref_factor;
                         int32_t components;
                         CarbonBlockSpan own_span;
                         uint64_t parent_data_ptr;
                         uint64_t parent_block_id_ptr;
                         CarbonBlockSpan parent_span;
                         uint64_t child_data_ptr;
                         uint64_t child_block_id_ptr;
                         CarbonBlockSpan child_span;
                         int32_t level;
                         int32_t level_scale;)

/** SubGrid field partition: packed SoA planes of @c count lanes. */
CARBON_WARP_DTYPE_FAMILY(CarbonSubPartition,
                         uint64_t data_ptr;
                         int64_t count;)

#undef CARBON_WARP_DTYPE_FAMILY

}  // namespace carbon_warp
