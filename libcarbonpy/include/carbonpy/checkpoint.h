#pragma once

#include <stdint.h>

#include "carbonpy/carbonpy.h"

/*
 * Checkpoint C ABI over carbon::CheckpointWriter / CheckpointReader for the Python grids.
 *
 * @p kind names the grid behind a handle: 0 = Dense (carbonpy_dense_new), 1 = Block
 * (carbonpy_block_new), 2 = Mgrid (carbonpy_mgrid_new). Field handles are the matching
 * carbonpy_*_field_new handles. Python fields live on the device only, so the shim stages
 * every per-GPU buffer through host memory: add() downloads it, load() downloads it, reads the
 * stored cells into it and uploads it back (halo / ghost cells keep their device values).
 *
 * @p format is 0 = bin, 1 = npy, 2 = npz; @p level is -1 for every level.
 *
 * Every call returns 0 on success, -1 on a null / invalid argument, and on a carbon error
 * -2 (std::invalid_argument), -3 (std::out_of_range, e.g. an unknown field name) or
 * -4 (any other error). carbonpy_checkpoint_last_error() returns the message of the calling
 * thread's last error.
 */

#ifdef __cplusplus
extern "C" {
#endif

CARBONPY_API auto
carbonpy_checkpoint_last_error() -> const char*;

CARBONPY_API auto
carbonpy_checkpoint_writer_new(void** handle,
                               int kind,
                               void* grid_handle,
                               const char* dir,
                               int64_t step,
                               double time) -> int;

CARBONPY_API auto
carbonpy_checkpoint_writer_add(void* handle,
                               const char* name,
                               void* field_handle,
                               int format,
                               int level) -> int;

CARBONPY_API auto
carbonpy_checkpoint_writer_commit(void* handle) -> int;

CARBONPY_API auto
carbonpy_checkpoint_writer_delete(void** handle) -> int;

CARBONPY_API auto
carbonpy_checkpoint_reader_new(void** handle,
                               int kind,
                               void* grid_handle,
                               const char* dir) -> int;

CARBONPY_API auto
carbonpy_checkpoint_reader_step(void* handle,
                                int64_t* out) -> int;

CARBONPY_API auto
carbonpy_checkpoint_reader_time(void* handle,
                                double* out) -> int;

CARBONPY_API auto
carbonpy_checkpoint_reader_topology_id(void* handle,
                                       uint64_t* out) -> int;

CARBONPY_API auto
carbonpy_checkpoint_reader_field_count(void* handle,
                                       int* out) -> int;

/** Copies field @p index 's name (NUL-terminated, truncated to @p capacity ) into @p out . */
CARBONPY_API auto
carbonpy_checkpoint_reader_field_name(void* handle,
                                      int index,
                                      char* out,
                                      int capacity) -> int;

/**
 * Describes field @p name : its dtype tag ("f32", "f64", "i32", "i64", "u8", NUL-terminated
 * into @p dtype_out ), component count, format (0 = bin, 1 = npy, 2 = npz) and stored level.
 */
CARBONPY_API auto
carbonpy_checkpoint_reader_field_info(void* handle,
                                      const char* name,
                                      char* dtype_out,
                                      int dtype_capacity,
                                      int* components,
                                      int* format,
                                      int* level) -> int;

/**
 * Loads field @p name into @p field_handle . @p default_value , when non-null, points at one
 * value of the field's dtype and fills the Mgrid levels a single-level checkpoint does not store.
 */
CARBONPY_API auto
carbonpy_checkpoint_reader_load(void* handle,
                                const char* name,
                                void* field_handle,
                                const void* default_value) -> int;

CARBONPY_API auto
carbonpy_checkpoint_reader_delete(void** handle) -> int;

/**
 * Reads the grid section of @p dir 's manifest without a grid: @p kind (as above, plus
 * 3 = DenseDisg), the finest extent, depth and refinement factor (1 for Dense / Block).
 */
CARBONPY_API auto
carbonpy_checkpoint_grid_info(const char* dir,
                              int* kind,
                              int64_t* extent_xyz,
                              int* depth,
                              int* ref_factor) -> int;

/** Rebuilds the Block of a Block checkpoint on @p system_handle (carbon::checkpoint::load_block). */
CARBONPY_API auto
carbonpy_block_new_from_checkpoint(void** handle,
                                   void* system_handle,
                                   const char* dir) -> int;

/** Rebuilds the Mgrid of an Mgrid checkpoint on @p system_handle (checkpoint::load_mgrid). */
CARBONPY_API auto
carbonpy_mgrid_new_from_checkpoint(void** handle,
                                   void* system_handle,
                                   const char* dir) -> int;

#ifdef __cplusplus
}
#endif
