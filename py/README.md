# Carbon Python / NVIDIA Warp bindings

CUDA-only Python bindings over `libcarbonpy`. Kernel launches use NVIDIA Warp with
**external native types** (`CarbonDenseSpan`, `CarbonDensePartition`, …) registered through
`warp.experimental.build.add_native_type()`.

## Warp dependency (required fork)

Upstream Warp does not yet ship external-source / external-type support. Carbon vendors the
fork maintained by Lukasz Stolarczyk as a **git submodule** at `warp/`:

```bash
git submodule update --init --recursive warp
./scripts/setup_warp.sh
```

The submodule tracks `https://github.com/nvlukasz/warp.git` on branch
`external-source-support-update2` (see `.gitmodules`). `setup_warp.sh` initializes the
submodule if needed, builds the native library (`python3 build_lib.py`), and `pip install -e`s it.

## libcarbonpy

Build Carbon with Python bindings enabled (CUDA backend only):

```bash
cmake -S . -B build-py -DCARBON_ENABLE_PYTHON=ON
cmake --build build-py -j
```

This produces `py/carbon/lib/linux_<arch>/libcarbonpy.so`.

## Usage sketch

```python
from typing import Any

import carbon
import warp as wp

gate = carbon.init(enable_warp=True)
system = carbon.System(gate)
dense = carbon.Dense(system, 8, 8, 8)
field = dense.new_field(components=1, dtype=wp.float32)  # f32/f64/i32/i64/u8


@carbon.kernel
def seed(loader, u):
    uh = loader.write(u)

    @loader.compute
    def body(idx: Any):
        g = uh.global_idx(idx)
        uh.write(idx, 0, wp.float32(carbon.ops.get_x(g)))


with seed(field) as k:
    k.run()
```

The object-oriented API mirrors Neon's Warp bindings: `System` owns the multi-GPU
state, grids (`Dense`, `Block`, `Mgrid`) are created from it, and `new_field(dtype=)`
mints scalar-typed field handles. Prefer `@carbon.kernel` over hand-written
`@wp.kernel` launches; every object exposes `delete()` and is usable as a context manager.

`carbon.System(gate, devices=[1, 0])` runs on the listed CUDA devices (default: all
visible). GPU index `g` everywhere else (partitions, spans, per-GPU `loader.array` lists)
is device `system.devices[g]`; `system.get_device_name(g)` gives its Warp device string.

`carbon.Mgrid(system, nx, ny, nz, sparsity_pattern_list=masks, sparsity_pattern_origins=origins)`
builds a sparse multi-resolution grid from per-level masks (level 0 finest, level-local
coordinates). As in Neon, the active set is derived from the masks: any 2³ block a mask touches
is activated whole, every active block activates its parent voxel one level coarser, and then
`cull_overlaps=True` drops refined voxels whose 26 neighbours are all refined and
`strong_balance=True` keeps neighbours within one level of each other.

Registration happens in `carbon.init(enable_warp=True)`, before any kernel that uses
Carbon types is defined.

## Kernels (`@carbon.kernel`)

A kernel is a factory: it runs once against a `carbon.Loader`, declares its field accesses
(each returns a handle), and registers one compute function. Carbon writes the compute body
into a generated module under `carbon_gen/` (Warp only compiles source it can read from a
file), turns every handle the body references into a kernel argument and every other free
variable into a closure constant of a `make()` factory. One compile then serves every GPU,
data view and grid of the same partition types. Nothing is captured by value in the source.

```python
from typing import Any

import carbon
import warp as wp

@carbon.kernel
def axpy(loader, x, y, a: float):
    xh = loader.read(x)
    yh = loader.read_write(y)

    @loader.compute
    def body(idx: Any):
        yh.write(idx, 0, a * xh.read(idx, 0) + yh.read(idx, 0))

k = axpy(x, y, 2.0)      # a carbon.Kernel (wraps a native carbon::Kernel)
k.run()                  # or Skeleton(system).sequence("s", [k]).run()
```

Loader calls:

| Call | Meaning |
|---|---|
| `loader.set_grid(grid, level=None)` | Iteration space; optional when it is the first field's grid. Multires grids need `level`. A `SubGrid` runs one thread per selected cell. |
| `loader.read(f)`, `loader.write(f)`, `loader.read_write(f)` | Same-cell access. Writes are always local; a kernel that writes a field it also stencil-reads declares both a `write` and a `read_stencil` handle. |
| `loader.read_stencil(f)` / `read(f, stencil=True)` | Neighbour reads; the skeleton inserts the halo update. |
| `read/write/read_write(f, parent=True / child=True)` | Multires: the kernel also touches the coarser / finer level (adds that dependency). |
| `loader.array([a0, a1, ...])` | A `wp.array` per GPU (a single array on one GPU) as a kernel argument; no skeleton dependency. |
| `loader.value(x, dtype=None)` | A scalar or vector as a runtime argument; `kernel.set(name=v)` updates it (by its compute-body name) without recompiling. |

Handles are partitions, and their operations are methods only. The methods bind to
`carbon_warp::ops` in the native headers:

- all grids: `read(idx, c)`, `write(idx, c, v)`, `global_idx(idx)`, `neighbour(idx, dx, dy, dz, c)`,
  `read_ngh(idx, dx, dy, dz, c, alt)`, `read_ngh(idx, carbon.ops.ngh_idx(dx, dy, dz), c, alt, valid)`
- Block: `is_valid(idx)`
- multires: `read_parent(idx, c)`, `read_child(idx, ox, oy, oz, c)`, `has_parent(idx)`, `has_child(idx)`,
  `has_finer_ngh(idx, ngh)`, `lbm_read_coarser_ngh(idx, ngh, c, alt, valid)`, `mres_lbm_store_op(idx, c, ngh, v)`
  (the last two are not available on `uint8` fields). On a multires level `L`, `global_idx` is in
  finest-level coordinates: the level-local coordinate times `ref_factor**L`.
- The free functions in `carbon.ops` are `get_x/get_y/get_z(global_idx)`, which return `int32`
  coordinates, `ngh_idx(dx, dy, dz)`, and `value(nv)` / `value_or(nv, alt)` / `valid(nv)` on the
  result of `neighbour`. `carbon.ops.set_and_validate` (Dense, after `carbon.launch.thread_ijk`)
  and `carbon.ops.set_from_thread` (Block, SubGrid) exist for generated code; compute bodies
  receive `idx` already set.
- Every grid stores `float32`, `float64`, `int32`, `int64` and `uint8` fields with 1, 2, 3, 4, 7,
  9, 15, 19 or 27 components.

Other free variables of the compute body (numbers, `wp.vec` values, `wp.func`s, objects) are
compile-time constants: each distinct value compiles once and is cached on disk, so re-runs
skip compilation. Use `loader.value` for values that change between launches.

`wp.func` helpers are called directly from the compute body; pass handles to them as
arguments rather than closing over them. See `py/examples/axpy.py`, `py/examples/jacobi_step.py`,
`py/examples/sub_grid_walls.py` and `tests/test_kernel_*.py`.

## Skeleton sequences

`Skeleton(system).sequence(name, kernels, occ=carbon.OCC.none())` then `run()` schedules
kernels with the C++ `carbon::Skeleton`: dependencies come from the handles' access tokens,
independent kernels run on separate streams, stencil reads get an auto-inserted halo update,
and `occ` (`none/standard/extended/twoWayExtended`) selects the Internal/Boundary overlap.
`inserted_halo_count()`, `kernel_streams()` and `ioToDot(path)` expose the schedule.

For a direct halo exchange outside a skeleton call `field.halo_update_run()` on a `DenseField`.

## Wheel packaging

After configuring/building with `-DCARBON_ENABLE_PYTHON=ON`:

```bash
CARBONPY_BUILD_DIR=$PWD/build-py pip install -e py/
```

`py/setup.py` copies `libcarbon.so` and `libcarbonpy.so` into the `carbon` package.

## Examples

See [`examples/README.md`](examples/README.md). Quick start:

```bash
export PYTHONPATH=warp:py
python3 py/examples/jacobi_step.py
python3 py/examples/salt_pepper_filter.py
```
