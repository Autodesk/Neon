#!/usr/bin/env python3
"""Bit-exact int64 Jacobi-style stencil over 1000 iterations (Dense, Skeleton ping-pong).

Each step computes v = (2 * u + sum of the 6 face neighbours) mod M, with 0 outside the
global domain. Values stay in [0, M) with M = 2**40 + 15, so they exceed the int32 range
while the largest intermediate, 8 * (M - 1) < 2**43, is far from the int64 limit. An
exact integer result makes any missed or stale halo plane show up as a wrong value
instead of floating-point drift.
"""

import unittest
from typing import Any

from _carbon_case import CarbonCase

# NZ splits evenly into 8-plane z-slabs on up to 8 GPUs (also 1, 2, 4).
NX, NY, NZ = 16, 12, 64
ITERATIONS = 1000
MODULUS = (1 << 40) + 15
SEED_SCALE = 1_000_003
SEED_OFFSET = 1 << 33


class CarbonKernelJacobiInt64(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @carbon.kernel
        def seed(loader, u):
            uh = loader.write(u)

            @loader.compute
            def body(idx: Any):
                g = uh.global_idx(idx)
                key = wp.int64(carbon.ops.get_x(g) + 31 * carbon.ops.get_y(g) + 997 * carbon.ops.get_z(g))
                uh.write(idx, 0, (key * wp.int64(SEED_SCALE) + wp.int64(SEED_OFFSET)) % wp.int64(MODULUS))

        @carbon.kernel
        def jacobi(loader, u, v):
            uh = loader.read_stencil(u)
            vh = loader.write(v)

            @loader.compute
            def body(idx: Any):
                zero = wp.int64(0)
                acc = wp.int64(2) * uh.read(idx, 0)
                acc += uh.read_ngh(idx, -1, 0, 0, 0, zero) + uh.read_ngh(idx, 1, 0, 0, 0, zero)
                acc += uh.read_ngh(idx, 0, -1, 0, 0, zero) + uh.read_ngh(idx, 0, 1, 0, 0, zero)
                acc += uh.read_ngh(idx, 0, 0, -1, 0, zero) + uh.read_ngh(idx, 0, 0, 1, 0, zero)
                vh.write(idx, 0, acc % wp.int64(MODULUS))

        cls.seed = staticmethod(seed)
        cls.jacobi = staticmethod(jacobi)

    def _seed_reference(self):
        np = self.np
        x, y, z = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
        key = (x + 31 * y + 997 * z).astype(np.int64)
        return (key * SEED_SCALE + SEED_OFFSET) % MODULUS

    def _step_reference(self, u):
        np = self.np
        p = np.pad(u, 1)
        acc = 2 * u
        acc = acc + p[:-2, 1:-1, 1:-1] + p[2:, 1:-1, 1:-1]
        acc = acc + p[1:-1, :-2, 1:-1] + p[1:-1, 2:, 1:-1]
        acc = acc + p[1:-1, 1:-1, :-2] + p[1:-1, 1:-1, 2:]
        return acc % MODULUS

    def _run(self, occ) -> None:
        np, wp, carbon = self.np, self.wp, self.carbon
        dense = self.keep(carbon.Dense(self.system, NX, NY, NZ, halo_radius=1))
        u = self.keep(dense.new_field(1, dtype=wp.int64))
        v = self.keep(dense.new_field(1, dtype=wp.int64))
        with self.seed(u) as k:
            k.run()

        expected = self._seed_reference()
        np.testing.assert_array_equal(u.to_numpy()[0], expected)
        self.assertGreater(int(expected.max()), np.iinfo(np.int32).max)

        kernels = [self.keep(self.jacobi(u, v)), self.keep(self.jacobi(v, u))]
        skeleton = carbon.Skeleton(self.system)
        skeleton.sequence("jacobi_int64", kernels, occ=occ)
        for _ in range(ITERATIONS // 2):
            skeleton.run()
        skeleton.delete()

        for _ in range(ITERATIONS):
            expected = self._step_reference(expected)

        got = u.to_numpy()[0]
        self.assertEqual(got.dtype, np.int64)
        bad = np.argwhere(got != expected)
        self.assertEqual(
            len(bad), 0, f"{len(bad)} wrong cells after {ITERATIONS} iterations on z planes {np.unique(bad[:, 2]).tolist()}"
        )
        self.assertTrue(bool((got >= 0).all() and (got < MODULUS).all()))
        self.assertGreater(int(got.max()), np.iinfo(np.int32).max)

    def test_skeleton_no_occ(self) -> None:
        self._run(self.carbon.OCC.none())

    def test_skeleton_standard_occ(self) -> None:
        self._run(self.carbon.OCC.standard())


if __name__ == "__main__":
    unittest.main()
