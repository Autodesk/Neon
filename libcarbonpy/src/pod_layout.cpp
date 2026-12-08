#include <carbonpy/carbonpy.h>
#include <carbonpy/pod_layout_checks.h>
#include <carbonpy/warp_dense.h>

#include <carbon/data_view.h>
#include <carbon/detail/dense/partition.h>

#include <cstddef>
#include <cstring>

namespace {

template <typename Pod,
          typename Native>
auto
copy_native(const Native& native,
            Pod* out) -> int {
  static_assert(sizeof(Pod) == sizeof(Native));
  if (out == nullptr) {
    return -1;
  }
  std::memcpy(out, &native, sizeof(Pod));
  return 0;
}

}  // namespace

extern "C" {

CARBONPY_API auto
carbonpy_sizeof_dense_span() -> int {
  return static_cast<int>(sizeof(CarbonDenseSpan));
}
CARBONPY_API auto
carbonpy_sizeof_dense_launch_span() -> int {
  return static_cast<int>(sizeof(CarbonDenseLaunchSpan));
}
CARBONPY_API auto
carbonpy_offsetof_dense_launch_span_data_view() -> int {
  return static_cast<int>(offsetof(CarbonDenseLaunchSpan, data_view));
}
CARBONPY_API auto
carbonpy_sizeof_dense_idx() -> int {
  return static_cast<int>(sizeof(CarbonDenseIdx));
}
CARBONPY_API auto
carbonpy_sizeof_dense_partition_data() -> int {
  return static_cast<int>(sizeof(CarbonDensePartitionData));
}
CARBONPY_API auto
carbonpy_sizeof_dense_partition() -> int {
  return static_cast<int>(sizeof(CarbonDensePartition));
}
CARBONPY_API auto
carbonpy_offsetof_dense_partition_span() -> int {
  return static_cast<int>(offsetof(CarbonDensePartition, span));
}
CARBONPY_API auto
carbonpy_sizeof_neighbour_value_u8() -> int {
  return static_cast<int>(sizeof(carbon_warp::CarbonNeighbourValueU8));
}
CARBONPY_API auto
carbonpy_sizeof_neighbour_value_f64() -> int {
  return static_cast<int>(sizeof(carbon_warp::CarbonNeighbourValueF64));
}

CARBONPY_API auto
carbonpy_probe_dense_span(CarbonDenseSpan* out) -> int {
  const carbon::detail::dense::Span span({11, 12, 13}, {14, 15, 16}, 17, 18, 19,
                                         carbon::BoundaryMode::PeriodicZ, {20.5F, 21.5F, 22.5F},
                                         23.5F);
  return copy_native(span, out);
}
CARBONPY_API auto
carbonpy_probe_dense_idx(CarbonDenseIdx* out) -> int {
  const carbon::detail::dense::Idx idx({31, 32, 33}, 34);
  return copy_native(idx, out);
}
CARBONPY_API auto
carbonpy_probe_dense_partition_data(CarbonDensePartitionData* out) -> int {
  const carbon::detail::dense::Partition<float, 1> part(
      reinterpret_cast<float*>(0x4142434445464748), carbon::DataView::Boundary,
      {49.5F, 50.5F, 51.5F}, 52.5F);
  return copy_native(part, out);
}

CARBONPY_API auto
carbonpy_sizeof_block_span() -> int {
  return static_cast<int>(sizeof(CarbonBlockSpan));
}

CARBONPY_API auto
carbonpy_offsetof_block_span_bitmask_ptr() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, bitmask_ptr));
}
CARBONPY_API auto
carbonpy_offsetof_block_span_connectivity_ptr() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, connectivity_ptr));
}
CARBONPY_API auto
carbonpy_offsetof_block_span_origins_ptr() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, origins_ptr));
}
CARBONPY_API auto
carbonpy_offsetof_block_span_block_count() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, block_count));
}
CARBONPY_API auto
carbonpy_offsetof_block_span_n_internal() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, n_internal));
}
CARBONPY_API auto
carbonpy_offsetof_block_span_iter_block_count() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, iter_block_count));
}
CARBONPY_API auto
carbonpy_offsetof_block_span_iter_block_offset() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, iter_block_offset));
}
CARBONPY_API auto
carbonpy_offsetof_block_span_mem_x() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, mem_x));
}
CARBONPY_API auto
carbonpy_offsetof_block_span_mem_y() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, mem_y));
}
CARBONPY_API auto
carbonpy_offsetof_block_span_mem_z() -> int {
  return static_cast<int>(offsetof(CarbonBlockSpan, mem_z));
}
CARBONPY_API auto
carbonpy_sizeof_mgrid_partition() -> int {
  return static_cast<int>(sizeof(CarbonMgridPartition));
}

CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_data_ptr() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, data_ptr));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_ref_factor() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, ref_factor));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_components() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, components));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_own_span() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, own_span));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_parent_data_ptr() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, parent_data_ptr));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_parent_block_id_ptr() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, parent_block_id_ptr));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_parent_span() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, parent_span));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_child_data_ptr() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, child_data_ptr));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_child_block_id_ptr() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, child_block_id_ptr));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_child_span() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, child_span));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_level() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, level));
}
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_level_scale() -> int {
  return static_cast<int>(offsetof(CarbonMgridPartition, level_scale));
}

}  // extern "C"
