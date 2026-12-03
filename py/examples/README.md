# Carbon Python examples

Runnable demos for the Warp + `libcarbonpy` bindings. They mirror the C++
programs under `examples/` but use Python containers and Warp `@wp.func` kernels.

## Prerequisites

```bash
git submodule update --init --recursive warp
./scripts/setup_warp.sh

cmake -S . -B build-py -DCARBON_ENABLE_PYTHON=ON
cmake --build build-py -j
```

## Running

From the repo root:

```bash
export PYTHONPATH=warp:py
python3 py/examples/jacobi_step.py
python3 py/examples/salt_pepper_filter.py
python3 py/examples/salt_pepper_filter.py --output /tmp/filtered.pgm --noisy-output /tmp/noisy.pgm
```

Every example uses all visible GPUs; restrict with `CUDA_VISIBLE_DEVICES=0` for a
single-GPU run. The salt-and-pepper demo defaults to `examples/data/astronaut.pgm` (same bundled
image as `examples/salt_pepper_filter.cu`).

## Scripts

| Script | C++ counterpart | Notes |
|--------|-----------------|-------|
| `jacobi_step.py` | Jacobi step in `examples/jacobi_unified.cu` | Ping-pong `carbon.kernel` pair under a Skeleton (auto halo, OCC) |
| `axpy.py` | — | Smallest `carbon.kernel` example: factory, loader handles, compute function |
| `sub_grid_walls.py` | — | `carbon.SubGrid` over the walls of a box, stencil reads of the parent grid |
| `salt_pepper_filter.py` | `examples/salt_pepper_filter.cu` | PGM load, noise, 3×3 median filter as a `carbon.kernel` stencil under a Skeleton, PSNR |

Shared helpers: `pgm_io.py` (P5 read/write), `_carbon_env.py` (path + Warp fork check).

## Limitations vs C++

The salt-and-pepper port covers the **Dense** grid only:

- No `--grid disg|block`, MPI, or OCC selection on the command line yet
