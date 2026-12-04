#!/usr/bin/env python3
"""Jacobi iterations (6-neighbour average) on a distributed Dense grid.

The kernels are the ones in jacobi_step.py. Only the System changes:
System.distributed starts MPI, pins this rank's GPU and opens the NCCL
communicator, and a Dense grid built on it gives every rank one z-slab of the
global domain. jacobi reads its input with loader.read_stencil, so the Skeleton
inserts halo updates that cross ranks over NCCL. Each rank checks its own slab;
the ranks then agree on one PASS / FAIL verdict.

Needs libcarbonpy built with -DCARBON_ENABLE_MPI=ON (scripts/py-mpi-cuda12.sh
builds and runs it in Docker). From the carbon repo root:

    mpirun -np 2 python3 py/examples/jacobi_step_mpi.py
    srun -n 4 --gpus-per-task=1 python3 py/examples/jacobi_step_mpi.py
    scripts/py-mpi-cuda12.sh py/examples/jacobi_step_mpi.py

In Docker multi-GPU runs, set NCCL_P2P_DISABLE=1 (the script does) so NCCL
Send/Recv do not hang on CUDA P2P; the communicator and halo path still use NCCL.
"""

from __future__ import annotations

import sys
from typing import Any

from _carbon_env import require_warp, setup_paths

setup_paths()
wp = require_warp()

import numpy as np  # noqa: E402

import carbon  # noqa: E402

N = 32
ITERATIONS = 4


def _jacobi_reference(u: np.ndarray) -> np.ndarray:
    p = np.pad(u, 1)
    acc = p[:-2, 1:-1, 1:-1] + p[2:, 1:-1, 1:-1] + p[1:-1, :-2, 1:-1]
    acc = acc + p[1:-1, 2:, 1:-1] + p[1:-1, 1:-1, :-2] + p[1:-1, 1:-1, 2:]
    return (acc / np.float32(6.0)).astype(np.float32)


def main() -> int:
    gate = carbon.init(enable_warp=True, distributed=True)
    try:
        system = carbon.System.distributed(gate)
    except RuntimeError as exc:
        raise SystemExit(f"jacobi_step_mpi: {exc}") from None
    rank, size = system.rank, system.world_size
    if size > N:
        raise SystemExit(f"jacobi_step_mpi: {size} ranks need at least one z layer each (N = {N})")

    @carbon.kernel
    def seed(loader, u):
        uh = loader.write(u)

        @loader.compute
        def body(idx: Any):
            g = uh.global_idx(idx)
            uh.write(idx, 0, wp.float32(carbon.ops.get_x(g) + carbon.ops.get_y(g) + carbon.ops.get_z(g)))

    @carbon.kernel
    def jacobi(loader, u, v):
        uh = loader.read_stencil(u)
        vh = loader.write(v)

        @loader.compute
        def body(idx: Any):
            zero = wp.float32(0.0)
            acc = uh.read_ngh(idx, -1, 0, 0, 0, zero) + uh.read_ngh(idx, 1, 0, 0, 0, zero)
            acc += uh.read_ngh(idx, 0, -1, 0, 0, zero) + uh.read_ngh(idx, 0, 1, 0, 0, zero)
            acc += uh.read_ngh(idx, 0, 0, -1, 0, zero) + uh.read_ngh(idx, 0, 0, 1, 0, zero)
            vh.write(idx, 0, acc / wp.float32(6.0))

    dense = carbon.Dense(system, N, N, N, halo_radius=1)
    u = dense.new_field(1, dtype=wp.float32)
    v = dense.new_field(1, dtype=wp.float32)

    # Global reference on every rank (cheap at 32^3; avoids a gather).
    gx, gy, gz = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    expected = (gx + gy + gz).astype(np.float32)

    kernels = [jacobi(u, v), jacobi(v, u)]
    # Force Warp to compile every kernel on this rank before any NCCL halo.
    # Otherwise a fast rank can enter the next collective while a slow rank is
    # still compiling, and both hang in cudaStreamSynchronize.
    with seed(u) as k:
        k.run()
    for k in kernels:
        k.run()
    if not system.all_ranks_equal(1):
        raise SystemExit("jacobi_step_mpi: ranks diverged during Warp warmup")
    with seed(u) as k:
        k.run()

    skeleton = carbon.Skeleton(system)
    skeleton.sequence("jacobi", kernels, occ=carbon.OCC.standard())
    for _ in range(ITERATIONS // 2):
        skeleton.run()
    for _ in range(ITERATIONS):
        expected = _jacobi_reference(expected)

    # to_numpy() is global-shaped but holds only this rank's slab: check owned z only.
    span = dense.get_span(0).span
    z0 = int(span.z_offset) + int(span.halo_z)
    z1 = z0 + int(span.haloed_z) - 2 * int(span.halo_z)
    us = u.to_numpy()[0][..., z0:z1]
    diff = float(np.abs(us - expected[..., z0:z1]).max())
    ok = diff < 1e-4
    print(
        f"rank {rank}/{size}: {system.get_device_name(0)} owns z [{z0}, {z1}) "
        f"halo updates={skeleton.inserted_halo_count()} "
        f"max |carbon - reference| = {diff:.3e}",
        flush=True,
    )

    passed = system.all_ranks_equal(int(ok)) and ok
    if rank == 0:
        print(f"jacobi_step_mpi: {'PASS' if passed else 'FAIL'} on {size} rank(s)", flush=True)

    skeleton.delete()
    for k in kernels:
        k.delete()
    u.delete()
    v.delete()
    dense.delete()
    system.delete()  # finalises MPI
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
