#pragma once

#include <carbonpy/carbonpy.h>
#include <carbonpy/sub_grid.h>
#include <carbonpy/warp_block.h>
#include <carbonpy/warp_dense.h>
#include <carbonpy/warp_mgrid.h>
#include <carbonpy/warp_partition_types.h>
#include <carbonpy/warp_sub_grid.h>

#include <cstddef>

namespace carbonpy::detail {

#define CARBONPY_CHECK_FIELD(WpType, CType, field)                 \
  static_assert(offsetof(WpType, field) == offsetof(CType, field), \
                "POD layout drift: " #WpType "::" #field " vs " #CType "::" #field)

#define CARBONPY_CHECK_SIZE(WpType, CType)                                           \
  static_assert(sizeof(WpType) == sizeof(CType), "POD layout drift: sizeof " #WpType \
                                                 " vs"                               \
                                                 " " #CType)

inline auto
check_dense_span_layout() -> void {
  CARBONPY_CHECK_SIZE(carbon_warp::CarbonDenseSpan, CarbonDenseSpan);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, iter_x);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, iter_y);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, iter_z);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, logic_x);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, logic_y);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, logic_z);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, pitch_xy);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, z_offset);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, halo_x);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, halo_y);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, halo_z);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, global_x);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, global_y);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, global_z);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, boundary_mode);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDenseSpan, CarbonDenseSpan, data_view);
}

inline auto
check_dense_partition_layout() -> void {
  CARBONPY_CHECK_SIZE(carbon_warp::CarbonDensePartitionF32, CarbonDensePartition);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDensePartitionF32, CarbonDensePartition, data_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDensePartitionF32, CarbonDensePartition, span);
  CARBONPY_CHECK_SIZE(carbon_warp::CarbonDensePartitionU8, CarbonDensePartition);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDensePartitionU8, CarbonDensePartition, data_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonDensePartitionU8, CarbonDensePartition, span);
}

inline auto
check_block_span_layout() -> void {
  CARBONPY_CHECK_SIZE(carbon_warp::CarbonBlockSpan, CarbonBlockSpan);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, bitmask_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, connectivity_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, origins_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, block_count);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, n_internal);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, iter_block_count);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, iter_block_offset);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, mem_x);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, mem_y);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockSpan, CarbonBlockSpan, mem_z);
}

inline auto
check_block_partition_layout() -> void {
  CARBONPY_CHECK_SIZE(carbon_warp::CarbonBlockPartitionF32, CarbonBlockPartition);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockPartitionF32, CarbonBlockPartition, data_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockPartitionF32, CarbonBlockPartition, components);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonBlockPartitionF32, CarbonBlockPartition, span);
}

inline auto
check_mgrid_partition_layout() -> void {
  CARBONPY_CHECK_SIZE(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, data_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, ref_factor);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, components);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, own_span);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, parent_data_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition,
                       parent_block_id_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, parent_span);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, child_data_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition,
                       child_block_id_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, child_span);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, level);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonMgridPartitionF32, CarbonMgridPartition, level_scale);
}

inline auto
check_sub_grid_layouts() -> void {
  CARBONPY_CHECK_SIZE(carbon_warp::CarbonSubDenseSpan, CarbonSubDenseSpan);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonSubDenseSpan, CarbonSubDenseSpan, table_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonSubDenseSpan, CarbonSubDenseSpan, lane_offset);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonSubDenseSpan, CarbonSubDenseSpan, lane_count);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonSubDenseSpan, CarbonSubDenseSpan, halo_z);
  CARBONPY_CHECK_SIZE(carbon_warp::CarbonSubPartitionF32, CarbonSubPartition);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonSubPartitionF32, CarbonSubPartition, data_ptr);
  CARBONPY_CHECK_FIELD(carbon_warp::CarbonSubPartitionF32, CarbonSubPartition, count);
  CARBONPY_CHECK_SIZE(carbon_warp::CarbonSubPartitionU8, CarbonSubPartition);
}

inline auto
check_all_pod_layouts() -> void {
  check_dense_span_layout();
  check_dense_partition_layout();
  check_block_span_layout();
  check_block_partition_layout();
  check_mgrid_partition_layout();
  check_sub_grid_layouts();
}

#undef CARBONPY_CHECK_FIELD
#undef CARBONPY_CHECK_SIZE

}  // namespace carbonpy::detail
