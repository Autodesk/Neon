#!/usr/bin/env python3
"""axpy (y = a * x + y) with carbon.kernel, one MPI rank per GPU.

The kernels are the ones in axpy.py. Only the System changes: System.distributed
starts MPI, pins this rank's GPU and opens the NCCL communicator, and a Dense grid
built on it gives every rank one z-slab of the global domain. Each rank checks its own slab; the ranks then agree on
one PASS / FAIL verdict. axpy reads only the local cell, so no field data crosses
ranks (NCCL halo exchanges appear once a kernel declares loader.read_stencil).

Needs libcarbonpy built with -DCARBON_ENABLE_MPI=ON (scripts/py-mpi-cuda12.sh builds
and runs it in Docker). From the carbon repo root:

    mpirun -np 2 python3 py/examples/axpy_mpi.py
    srun -n 4 --gpus-per-task=1 python3 py/examples/axpy_mpi.py
"""

from __future__ import annotations

import sys
from typing import Any

from _carbon_env import require_warp, setup_paths

setup_paths()
wp = require_warp()

import numpy as np  # noqa: E402

import carbon  # noqa: E402

NC = 2  # components per cell
NX, NY, NZ = 32, 24, 16  # global extent; z is split across ranks


@carbon.kernel
def seed(loader: carbon.Loader, x, y):
    xh = loader.write(x)
    yh = loader.write(y)

    @loader.compute
    def body(idx: Any):
        g = xh.global_idx(idx)
        v = wp.float32(carbon.ops.get_x(g) + 2 * carbon.ops.get_y(g) + 3 * carbon.ops.get_z(g))
        for c in range(NC):
            xh.write(idx, c, v + wp.float32(c))
            yh.write(idx, c, wp.float32(1.0))


@carbon.kernel
def axpy(loader: carbon.Loader, x, y, a: float):
    xh = loader.read(x)
    yh = loader.read_write(y)

    @loader.compute
    def body(idx: Any):
        for c in range(NC):
            yh.write(idx, c, a * xh.read(idx, c) + yh.read(idx, c))


def main() -> int:
    gate = carbon.init(enable_warp=True, distributed=True)
    try:
        system = carbon.System.distributed(gate)
    except RuntimeError as exc:
        raise SystemExit(f"axpy_mpi: {exc}") from None
    rank, size = system.rank, system.world_size
    if size > NZ:
        raise SystemExit(f"axpy_mpi: {size} ranks need at least one z layer each (NZ = {NZ})")

    grid = carbon.Dense(system, NX, NY, NZ)
    x = grid.new_field(NC, dtype=wp.float32)
    y = grid.new_field(NC, dtype=wp.float32)

    seed(x, y).run()

    k = axpy(x, y, 2.0)
    k.run()  # direct launch on this rank's GPU

    skeleton = carbon.Skeleton(system)
    skeleton.sequence("axpy", [k])
    skeleton.run()  # same kernel through the skeleton

    # to_numpy() is global-shaped but holds only this rank's slab: check owned z only.
    span = grid.get_span(0).span
    z0 = int(span.z_offset) + int(span.halo_z)
    z1 = z0 + int(span.haloed_z) - 2 * int(span.halo_z)
    xs = x.to_numpy()[..., z0:z1]
    ys = y.to_numpy()[..., z0:z1]

    gx, gy, gz = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(z0, z1), indexing="ij")
    x_expected = np.stack([gx + 2 * gy + 3 * gz + c for c in range(NC)]).astype(np.float32)
    x_err = float(abs(xs - x_expected).max())
    y_err = float(abs(ys - (1.0 + 2 * (2.0 * xs))).max())
    ok = x_err < 1e-4 and y_err < 1e-4
    print(
        f"rank {rank}/{size}: {system.get_device_name(0)} owns z [{z0}, {z1}) "
        f"max |x - expected| = {x_err}, max |y - expected| = {y_err}",
        flush=True,
    )

    passed = system.all_ranks_equal(int(ok)) and ok
    if rank == 0:
        print(f"axpy_mpi: {'PASS' if passed else 'FAIL'} on {size} rank(s)", flush=True)

    skeleton.delete()
    k.delete()
    x.delete()
    y.delete()
    grid.delete()
    system.delete()  # finalises MPI
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
