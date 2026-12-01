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

/** Number of threads launched for (@p gpu, @p data_view); 0 skips the launch. */
CARBONPY_API auto
carbonpy_kernel_set_launch_size(void* kernel_handle,
                                int gpu,
                                int data_view,
                                uint64_t threads) -> int;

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
