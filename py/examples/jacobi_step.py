#!/usr/bin/env python3
"""Jacobi iterations (6-neighbour average) on a multi-GPU Dense grid with carbon.kernel.

Two kernels ping-pong between ``u`` and ``v``; the skeleton inserts the halo
updates their stencil reads need and overlaps them with interior work.
"""

from typing import Any

import numpy as np

from _carbon_env import require_libcarbonpy, require_warp, setup_paths

setup_paths()

N = 32
ITERATIONS = 4


def _jacobi_reference(u: np.ndarray) -> np.ndarray:
    p = np.pad(u, 1)
    acc = p[:-2, 1:-1, 1:-1] + p[2:, 1:-1, 1:-1] + p[1:-1, :-2, 1:-1]
    acc = acc + p[1:-1, 2:, 1:-1] + p[1:-1, 1:-1, :-2] + p[1:-1, 1:-1, 2:]
    return (acc / np.float32(6.0)).astype(np.float32)


def main() -> int:
    require_libcarbonpy(setup_paths())
    wp = require_warp()

    import carbon

    gate = carbon.init(enable_warp=True)
    if gate.lib.carbonpy_device_count() <= 0:
        print("jacobi_step: no CUDA devices visible")
        return 1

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

    system = carbon.System(gate)
    dense = carbon.Dense(system, N, N, N, halo_radius=1)
    u = dense.new_field(1, dtype=wp.float32)
    v = dense.new_field(1, dtype=wp.float32)
    with seed(u) as k:
        k.run()
    expected = u.to_numpy()[0]

    kernels = [jacobi(u, v), jacobi(v, u)]
    skeleton = carbon.Skeleton(system)
    skeleton.sequence("jacobi", kernels, occ=carbon.OCC.standard())
    for _ in range(ITERATIONS // 2):
        skeleton.run()
    for _ in range(ITERATIONS):
        expected = _jacobi_reference(expected)

    diff = float(np.abs(u.to_numpy()[0] - expected).max())
    print(
        f"jacobi_step: gpus={gate.lib.carbonpy_device_count()} iterations={ITERATIONS} "
        f"halo updates={skeleton.inserted_halo_count()} max |carbon - reference| = {diff:.3e}"
    )

    skeleton.delete()
    for k in kernels:
        k.delete()
    for obj in (v, u, dense, system):
        obj.delete()
    return 0 if diff < 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
