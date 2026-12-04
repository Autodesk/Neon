# Warp bindings: deferred work

Items from the 2026-12 review of the Python/Warp binding layer that were not fixed in that
pass. Paths are relative to `carbon/`; line numbers are as of the structure refactor that
followed the review.

## Correctness

- **Mgrid cross-level reads are unguarded.** `carbon_mgrid_parent_read_*` and
  `carbon_mgrid_child_read_*` in `libcarbonpy/include/carbonpy/warp_mgrid.h` (parent read
  from line ~73, child read from ~205, one copy per dtype) index
  `parent_block_id_ptr[block_idx]` / `child_block_id_ptr[...]` without checking for
  `kMgridInvalidBlockIdx`. Calling `read_parent` on a voxel with no parent (or `read_child`
  where no child exists) reads out of bounds. XLB guards with `has_parent` / `has_child`,
  but nothing enforces it.
  Fix: return `ValueType(0)` when the block id is invalid. Test: `read_parent` on the
  coarsest level, and `read_child` on a voxel without children, return 0.

- **Periodic-z Dense grids cannot be created from Python.** `carbonpy_dense_new`
  (`libcarbonpy/src/dense.cpp` ~line 90) hardcodes `carbon::BoundaryMode::Open`, and the
  Warp Dense ops call the native `Partition::neighbour` with its default
  `BoundaryMode::Open` template argument (`carbon_dense_neighbour` in `warp_dense.h`).
  Fix: add a `boundary_mode` argument to `carbonpy_dense_new` (`carbonpy.h`, ctypes argtypes
  in `py/carbon/gate.py`) and a `periodic_z: bool = False` keyword on `carbon.Dense`, and
  route `neighbour` / `read_ngh` on such grids to `neighbour<BoundaryMode::PeriodicZ>` (for
  example a mode chosen when the kernel is stamped, so Open grids keep the branch-free path).
  Test: on a periodic grid, after a halo update, `neighbour(idx, 0, 0, +1)` on the top plane
  is valid and returns the bottom plane's value (1 and 2 GPUs).

## Inconsistencies (no wrong results today)

- **Block/Mgrid partitions ignore `data_view`.** `carbonpy_block_field_get_partition`
  (`libcarbonpy/src/block.cpp` lines ~220/236) and the Mgrid equivalent in `mgrid.cpp` take
  `data_view` but always embed the Standard-view span. Harmless now because only
  `set_from_thread` reads the per-view fields (`iter_block_count`, `iter_block_offset`), and
  it uses the per-view span passed as kernel argument 0. Fix: pass `int_to_view(data_view)`
  to the span fill, and update the "Standard-view span" comment on the Block partition in
  `warp_partition_types.h`.
- **Block brick size is hardcoded twice.** `kBlockMemX/Y/Z = 8` and the 16-word bitmask in
  `warp_block.h` ignore `span.mem_*`, which `block.cpp` fills from `SBlock::MemX/Y/Z`.
  Fix: `static_assert(SBlock::MemX == 8 && SBlock::MemY == 8 && SBlock::MemZ == 8)` in
  `block.cpp`.
- **Dense span gaps.** `CarbonDenseSpan` mirrors `origin` / `spacing`, but they are not
  registered as kernel-visible fields, so kernels cannot compute physical coordinates;
  `get_x/y/z` in `warp_carbon.h` truncate to `int32`.

## Minor findings (from the review agents, not yet verified)

- `set_from_thread` / `thread_coords` / `launch::thread_ijk` are CUDA-only
  (`#if defined(__CUDA_ARCH__)` in `warp_carbon.h` / `warp_launch.h`); fine while kernels are
  CUDA-only.
- `carbonpy_shutdown` is a no-op and Python never calls it.
- `carbonpy_skeleton_run` ignores `stream_idx`; an unknown OCC mode silently becomes `None`
  (`libcarbonpy/src/skeleton.cpp`).
- `check_cu` in `cuda_driver.cpp` returns positive `CUresult` codes while the rest of the
  C interface returns -1.
- `py/carbon/sub_grid.py` declares the `carbonpy_sub_grid_field_get_partition` out-argument
  as `c_void_p` rather than `POINTER(CarbonSubPartition)`.
- `int_to_view` is copied into each `libcarbonpy/src/*.cpp`.
- The codegen memo (`py/carbon/codegen.py`) grows without bound and keys non-primitive
  closure constants by `id()`: equal-valued objects recompile rather than share (never a
  wrong kernel, since the memo keeps the objects alive).
