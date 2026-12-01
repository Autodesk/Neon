#pragma once

#include <carbonpy/carbonpy.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** POD span of a carbon::SubGrid<Dense> for one (GPU, data view): the lanes of that view. */
struct CarbonSubDenseSpan {
  uint64_t table_ptr;
  int64_t lane_offset;
  int64_t lane_count;
  int64_t halo_z;
};

/** POD partition of a SubGrid field: packed SoA planes of @c count lanes. */
struct CarbonSubPartition {
  uint64_t data_ptr;
  int64_t count;
};

/**
 * Builds a carbon::SubGrid<Dense> from a one-component uint8 label field of the same Dense
 * grid: the owned cells whose label is one of @p labels . The region mask is the union of
 * those labels.
 */
CARBONPY_API auto
carbonpy_dense_sub_grid_new(void** handle,
                            void* dense_handle,
                            void* label_field_handle,
                            const uint8_t* labels,
                            int label_count,
                            const char* name) -> int;

CARBONPY_API auto
carbonpy_sub_grid_delete(void** handle) -> int;

CARBONPY_API auto
carbonpy_sub_grid_count(void* handle,
                        int gpu,
                        int64_t* count,
                        int64_t* internal_count) -> int;

CARBONPY_API auto
carbonpy_sub_grid_get_span(void* handle,
                           int gpu,
                           int data_view,
                           struct CarbonSubDenseSpan* out_span) -> int;

/** Writes the global (x, y, z) of every lane on @p gpu into @p out (3 * count values). */
CARBONPY_API auto
carbonpy_sub_grid_global_locations(void* handle,
                                   int gpu,
                                   int64_t* out) -> int;

/** @p dtype is a carbonpy::detail::CarbonDtype; @p components in [1, 4]. */
CARBONPY_API auto
carbonpy_sub_grid_field_new(void** handle,
                            void* sub_grid_handle,
                            int components,
                            int dtype) -> int;

CARBONPY_API auto
carbonpy_sub_grid_field_delete(void** handle) -> int;

CARBONPY_API auto
carbonpy_sub_grid_field_get_partition(void* field_handle,
                                      int gpu,
                                      struct CarbonSubPartition* out_part) -> int;

/** Presets the SubGrid's region mask on every Map token recorded so far on a kernel. */
CARBONPY_API auto
carbonpy_kernel_set_sub_grid_region(void* kernel_handle,
                                    void* sub_grid_handle) -> int;

#ifdef __cplusplus
}
#endif
