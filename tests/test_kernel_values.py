#!/usr/bin/env python3
"""Runtime scalar / vector kernel arguments via loader.value and Kernel.set."""

import unittest
from typing import Any

import numpy as np

from _carbon_case import CarbonCase

N = 8


class CarbonKernelValues(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @carbon.kernel
        def affine(loader, u, scale: float, step: int, shift):
            uh = loader.write(u)
            a = loader.value(scale)
            t = loader.value(step)
            v = loader.value(shift, dtype=wp.vec3f)

            @loader.compute
            def body(idx: Any):
                g = uh.global_idx(idx)
                x = wp.float32(carbon.ops.get_x(g))
                uh.write(idx, 0, a * x + wp.float32(t) + v[2])

        @carbon.kernel
        def wide(loader, u, value):
            uh = loader.write(u)
            c = loader.value(value, dtype=wp.float64)

            @loader.compute
            def body(idx: Any):
                uh.write(idx, 0, wp.float32(c * wp.float64(0.5)))

        cls.affine = staticmethod(affine)
        cls.wide = staticmethod(wide)

    def setUp(self) -> None:
        super().setUp()
        wp, carbon = self.wp, self.carbon
        self.dense = self.keep(carbon.Dense(self.system, N, N, N))
        self.u = self.keep(self.dense.new_field(1, dtype=wp.float32))

    def _expected(self, a: float, t: int, shift_z: float) -> np.ndarray:
        x = np.arange(N, dtype=np.float32)[:, None, None]
        return np.broadcast_to(np.float32(a) * x + np.float32(t) + np.float32(shift_z), (N, N, N))

    def test_set_needs_no_recompile(self) -> None:
        carbon = self.carbon
        with self.affine(self.u, 2.0, 1, (0.0, 0.0, 0.5)) as k:
            k.run()
            np.testing.assert_array_equal(self.u.to_numpy()[0], self._expected(2.0, 1, 0.5))
            compiles = carbon.codegen.stats["compiles"]
            k.set(a=3.0, t=7, v=(0.0, 0.0, -1.0))
            k.run()
            np.testing.assert_array_equal(self.u.to_numpy()[0], self._expected(3.0, 7, -1.0))
        with self.affine(self.u, 5.0, 2, (1.0, 1.0, 1.0)) as k:
            k.run()
            np.testing.assert_array_equal(self.u.to_numpy()[0], self._expected(5.0, 2, 1.0))
        self.assertEqual(carbon.codegen.stats["compiles"], compiles)

    def test_set_between_skeleton_runs(self) -> None:
        carbon = self.carbon
        k = self.keep(self.affine(self.u, 1.0, 0, (0.0, 0.0, 0.0)))
        skeleton = carbon.Skeleton(self.system)
        skeleton.sequence("affine", [k])
        for step in range(3):
            k.set(t=step)
            skeleton.run()
            np.testing.assert_array_equal(self.u.to_numpy()[0], self._expected(1.0, step, 0.0))
        skeleton.delete()

    def test_float64_value(self) -> None:
        with self.wide(self.u, 3.0) as k:
            k.run()
            np.testing.assert_array_equal(self.u.to_numpy()[0], np.full((N, N, N), 1.5, dtype=np.float32))
            k.set(c=-4.0)
            k.run()
            np.testing.assert_array_equal(self.u.to_numpy()[0], np.full((N, N, N), -2.0, dtype=np.float32))

    def test_rules(self) -> None:
        carbon = self.carbon
        with self.affine(self.u, 1.0, 0, (0.0, 0.0, 0.0)) as k:
            with self.assertRaisesRegex(KeyError, "have \\[.a., .t., .v.\\]"):
                k.set(sclae=1.0)

        @carbon.kernel
        def bad(loader, u):
            loader.write(u)
            loader.value("text")

            @loader.compute
            def body(idx: Any):
                pass

        with self.assertRaisesRegex(TypeError, "dtype="):
            bad(self.u)


if __name__ == "__main__":
    unittest.main()
