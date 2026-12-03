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
| `axpy_mpi.py` | — | `axpy.py`'s kernels on a distributed System: one MPI rank per GPU, one z-slab per rank (see below) |
| `sub_grid_walls.py` | — | `carbon.SubGrid` over the walls of a box, stencil reads of the parent grid |
| `salt_pepper_filter.py` | `examples/salt_pepper_filter.cu` | PGM load, noise, 3×3 median filter as a `carbon.kernel` stencil under a Skeleton, PSNR |

Shared helpers: `pgm_io.py` (P5 read/write), `_carbon_env.py` (path + Warp fork check).

## MPI + NCCL (`axpy_mpi.py`)

`axpy_mpi.py` needs a `libcarbonpy` built with `-DCARBON_ENABLE_MPI=ON`; with the default build
it exits with a rebuild hint. No Python MPI package is needed: `carbon.System.distributed(gate)`
starts MPI, pins this rank's GPU and opens the NCCL communicator. Launch one process per GPU:

```bash
mpirun -np 2 python3 py/examples/axpy_mpi.py
srun -n 4 --gpus-per-task=1 python3 py/examples/axpy_mpi.py
```

`CARBONPY_LIB=/path/to/libcarbonpy.so` picks the MPI build when it is not the one in
`py/carbon/lib`. `scripts/py-mpi-cuda12.sh` does everything in the `carbon-cuda:local` image
(`docker/Dockerfile.cuda`): it builds Warp and the MPI `libcarbonpy` under `build-mpi-py/`,
then runs `mpirun -np ${NP:-2}`. Each rank checks only the z-slab it owns, and the ranks
agree on one PASS / FAIL. axpy reads only the local cell, so no field data crosses ranks; halo
exchanges over NCCL start once a kernel uses `loader.read_stencil`.

## Limitations vs C++

The salt-and-pepper port covers the **Dense** grid only:

- No `--grid disg|block`, MPI, or OCC selection on the command line yet
