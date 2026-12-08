#pragma once

#include <stdint.h>

#if defined(_WIN32)
#if defined(CARBONPY_EXPORTS)
#define CARBONPY_API __declspec(dllexport)
#else
#define CARBONPY_API __declspec(dllimport)
#endif
#else
#define CARBONPY_API __attribute__((visibility("default")))
#endif

#include "carbonpy/warp_partition_types.h"

// Transport PODs filled through this interface. Partitions are type-erased: every dtype
// variant shares the F32 layout. @c get_partition fills the embedded span per data view.
using CarbonDenseSpan = carbon_warp::CarbonDenseSpan;
using CarbonDenseLaunchSpan = carbon_warp::CarbonDenseLaunchSpan;
using CarbonDenseIdx = carbon_warp::CarbonDenseIdx;
using CarbonDensePartitionData = carbon_warp::CarbonDensePartitionData;
using CarbonBlockSpan = carbon_warp::CarbonBlockSpan;
using CarbonSubDenseSpan = carbon_warp::CarbonSubDenseSpan;
using CarbonDensePartition = carbon_warp::CarbonDensePartition;
using CarbonBlockPartition = carbon_warp::CarbonBlockPartition;
using CarbonMgridPartition = carbon_warp::CarbonMgridPartition;
using CarbonSubPartition = carbon_warp::CarbonSubPartition;

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque library lifetime — idempotent. Returns 0 on success. */
CARBONPY_API auto
carbonpy_init() -> int;

CARBONPY_API auto
carbonpy_shutdown() -> int;

CARBONPY_API auto
carbonpy_device_count() -> int;

CARBONPY_API auto
carbonpy_system_new(void** handle) -> int;

/** System over the CUDA devices @p device_ids (distinct, visible ordinals; @p count >= 1). GPU
 * index @c g of the System is device @c device_ids[g]. */
CARBONPY_API auto
carbonpy_system_new_devices(void** handle,
                            const int* device_ids,
                            int count) -> int;

/** Number of GPUs in the System, or -1 on a null handle. */
CARBONPY_API auto
carbonpy_system_gpu_count(void* handle) -> int;

/** CUDA device ordinal of the System's GPU @p gpu, or -1 if out of range. */
CARBONPY_API auto
carbonpy_system_device_id(void* handle,
                          int gpu) -> int;

CARBONPY_API auto
carbonpy_system_delete(void** handle) -> int;

/** 1 when libcarbonpy was built with MPI + NCCL (@c CARBON_ENABLE_MPI=ON), else 0. */
CARBONPY_API auto
carbonpy_has_distributed() -> int;

/** One-GPU System for this MPI rank: initialises MPI (unless the host application already did)
 * and pins the rank's CUDA device. Deleting the System finalises MPI if it initialised it.
 * Returns -2 when libcarbonpy was built without MPI. */
CARBONPY_API auto
carbonpy_system_new_distributed(void** handle) -> int;

/** MPI rank of this process, or 0 for a single-process System; -1 on a null handle. */
CARBONPY_API auto
carbonpy_system_world_rank(void* handle) -> int;

/** Number of MPI ranks, or 1 for a single-process System; -1 on a null handle. */
CARBONPY_API auto
carbonpy_system_world_size(void* handle) -> int;

/** Collective over every rank: 1 iff every rank passed the same @p value, else 0; -1 on error.
 * Always 1 for a single-process System. */
CARBONPY_API auto
carbonpy_system_all_ranks_equal(void* handle,
                                uint64_t value) -> int;

CARBONPY_API auto
carbonpy_dense_new(void** handle,
                   void* system_handle,
                   int64_t extent_x,
                   int64_t extent_y,
                   int64_t extent_z,
                   int halo_radius) -> int;

CARBONPY_API auto
carbonpy_dense_delete(void** handle) -> int;

/** @p dtype is a carbonpy::detail::CarbonDtype (0=f32, 1=f64, 2=i32, 3=i64, 4=u8). */
CARBONPY_API auto
carbonpy_dense_field_new(void** handle,
                         void* dense_handle,
                         int components,
                         int dtype) -> int;

CARBONPY_API auto
carbonpy_dense_field_delete(void** handle) -> int;

/** Native span of GPU @p device (a byte copy of carbon::Dense::Span) plus @p data_view. */
CARBONPY_API auto
carbonpy_dense_get_span(void* dense_handle,
                        int device,
                        int data_view,
                        CarbonDenseLaunchSpan* out_span) -> int;

/** carbon::Dense::Span::iter_extent(@p data_view) of GPU @p device, written to @p out_extent[3]. */
CARBONPY_API auto
carbonpy_dense_get_iter_extent(void* dense_handle,
                               int device,
                               int data_view,
                               int64_t* out_extent) -> int;

/** Native carbon::Dense compute block for (@p device, @p data_view), written to @p out_block[3]. */
CARBONPY_API auto
carbonpy_dense_get_launch_block(void* dense_handle,
                                int device,
                                int data_view,
                                uint32_t* out_block) -> int;

/** Dispatches on the field's stored dtype; the partition POD is type-erased. */
CARBONPY_API auto
carbonpy_dense_field_get_partition(void* field_handle,
                                   int device,
                                   int data_view,
                                   CarbonDensePartition* out_part) -> int;

CARBONPY_API auto
carbonpy_dense_halo_new(void** handle,
                        void* field_handle) -> int;

CARBONPY_API auto
carbonpy_dense_halo_run(void* halo_handle,
                        void* system_handle) -> int;

CARBONPY_API auto
carbonpy_dense_halo_delete(void** handle) -> int;

CARBONPY_API auto
carbonpy_block_new(void** handle,
                   void* system_handle,
                   int64_t extent_x,
                   int64_t extent_y,
                   int64_t extent_z) -> int;

CARBONPY_API auto
carbonpy_block_delete(void** handle) -> int;

/** @p dtype is a carbonpy::detail::CarbonDtype (0=f32, 1=f64, 2=i32, 3=i64, 4=u8). */
CARBONPY_API auto
carbonpy_block_field_new(void** handle,
                         void* block_handle,
                         int components,
                         int dtype) -> int;

CARBONPY_API auto
carbonpy_block_field_delete(void** handle) -> int;

CARBONPY_API auto
carbonpy_block_get_span(void* block_handle,
                        int device,
                        int data_view,
                        CarbonBlockSpan* out_span) -> int;

/** Dispatches on the field's stored dtype; the partition POD is type-erased. */
CARBONPY_API auto
carbonpy_block_field_get_partition(void* field_handle,
                                   int device,
                                   int data_view,
                                   CarbonBlockPartition* out_part) -> int;

/** POD layout introspection for ctypes / Warp drift guards. */
CARBONPY_API auto
carbonpy_sizeof_dense_span() -> int;
CARBONPY_API auto
carbonpy_sizeof_dense_launch_span() -> int;
CARBONPY_API auto
carbonpy_offsetof_dense_launch_span_data_view() -> int;
CARBONPY_API auto
carbonpy_sizeof_dense_idx() -> int;
CARBONPY_API auto
carbonpy_sizeof_dense_partition_data() -> int;
CARBONPY_API auto
carbonpy_sizeof_dense_partition() -> int;
CARBONPY_API auto
carbonpy_offsetof_dense_partition_span() -> int;
CARBONPY_API auto
carbonpy_sizeof_neighbour_value_u8() -> int;
CARBONPY_API auto
carbonpy_sizeof_neighbour_value_f64() -> int;

/** Byte copies of native Dense objects built from fixed sentinel values (see
 * tests/test_pod_layout.py): pin every mirror field to the native member it copies. */
CARBONPY_API auto
carbonpy_probe_dense_span(CarbonDenseSpan* out) -> int;
CARBONPY_API auto
carbonpy_probe_dense_idx(CarbonDenseIdx* out) -> int;
CARBONPY_API auto
carbonpy_probe_dense_partition_data(CarbonDensePartitionData* out) -> int;

CARBONPY_API auto
carbonpy_sizeof_block_span() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_bitmask_ptr() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_connectivity_ptr() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_origins_ptr() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_block_count() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_n_internal() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_iter_block_count() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_iter_block_offset() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_mem_x() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_mem_y() -> int;
CARBONPY_API auto
carbonpy_offsetof_block_span_mem_z() -> int;

CARBONPY_API auto
carbonpy_sizeof_mgrid_partition() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_data_ptr() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_ref_factor() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_components() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_own_span() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_parent_data_ptr() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_parent_block_id_ptr() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_parent_span() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_child_data_ptr() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_child_block_id_ptr() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_child_span() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_level() -> int;
CARBONPY_API auto
carbonpy_offsetof_mgrid_partition_level_scale() -> int;

#ifdef __cplusplus
}
#endif
