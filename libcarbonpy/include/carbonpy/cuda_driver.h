#pragma once

#include <stddef.h>
#include <stdint.h>

#include "carbonpy/carbonpy.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Per-GPU CUDA contexts and stream slots shared by the kernels launched through it. */
CARBONPY_API auto
carbonpy_cuda_driver_new(void** handle,
                         void* system_handle) -> int;

CARBONPY_API auto
carbonpy_cuda_driver_delete(void** handle) -> int;

/**
 * A Warp-generated carbon::Kernel: an external-ABI entry point taking
 * @p arg_count by-value POD arguments (span and partitions) whose bytes are set
 * per (gpu, data_view); one module per GPU serves every data view.
 */
CARBONPY_API auto
carbonpy_kernel_new(void** handle,
                    void* driver_handle,
                    int arg_count,
                    const char* name) -> int;

/** Sync the driver streams, unload the kernel's modules, then free it. */
CARBONPY_API auto
carbonpy_kernel_delete(void** handle) -> int;

/** Copy @p size bytes into argument @p slot for (@p gpu, @p data_view). */
CARBONPY_API auto
carbonpy_kernel_set_arg(void* kernel_handle,
                        int gpu,
                        int data_view,
                        int slot,
                        const void* data,
                        size_t size) -> int;

/** 1-D launch of @p threads threads for (@p gpu, @p data_view); 0 skips the launch. */
CARBONPY_API auto
carbonpy_kernel_set_launch_size(void* kernel_handle,
                                int gpu,
                                int data_view,
                                uint64_t threads) -> int;

/**
 * 3-D launch covering @p extent_* for (@p gpu, @p data_view). The requested block is shrunk to
 * the shape that keeps the most warps resident for the function loaded on @p gpu, so call this
 * after @ref carbonpy_kernel_load_function. An empty extent skips the launch.
 */
CARBONPY_API auto
carbonpy_kernel_set_launch_shape(void* kernel_handle,
                                 int gpu,
                                 int data_view,
                                 int64_t extent_x,
                                 int64_t extent_y,
                                 int64_t extent_z,
                                 uint32_t block_x,
                                 uint32_t block_y,
                                 uint32_t block_z) -> int;

/** Write the launch grid then block for (@p gpu, @p data_view) to @p out_shape[6]. */
CARBONPY_API auto
carbonpy_kernel_get_launch_shape(void* kernel_handle,
                                 int gpu,
                                 int data_view,
                                 uint32_t* out_shape) -> int;

/** Load @p symbol from the module at @p path on @p gpu (shared by all data views). */
CARBONPY_API auto
carbonpy_kernel_load_function(void* kernel_handle,
                              int gpu,
                              const char* path,
                              const char* symbol) -> int;

/**
 * Record an access token. @p grid_kind is 0 = dense, 1 = block, 2 = mgrid,
 * 3 = SubGrid field; @p level is only used for mgrid fields.
 */
CARBONPY_API auto
carbonpy_kernel_add_token(void* kernel_handle,
                          int grid_kind,
                          void* field_handle,
                          int level,
                          int access_mode,
                          int access_pattern) -> int;

CARBONPY_API auto
carbonpy_kernel_run(void* kernel_handle,
                    int stream_idx,
                    int data_view) -> int;

#ifdef __cplusplus
}
#endif
