#!/usr/bin/env python3
"""Warp arrays as kernel arguments via loader.array."""

import unittest
from typing import Any

import numpy as np

from _carbon_case import CarbonCase

NX, NY, NZ = 6, 5, 8


class CarbonKernelArray(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @carbon.kernel
        def scatter(loader, u, dst, counts):
            uh = loader.write(u)
            out = loader.array(dst)
            per_gpu = loader.array(counts)

            @loader.compute
            def body(idx: Any):
                g = uh.global_idx(idx)
                x = carbon.ops.get_x(g)
                y = carbon.ops.get_y(g)
                z = carbon.ops.get_z(g)
                v = wp.float32(x + 10 * y + 100 * z)
                uh.write(idx, 0, v)
                out[x, y, z] = v
                wp.atomic_add(per_gpu, 0, 1)

        cls.scatter = staticmethod(scatter)

    def setUp(self) -> None:
        super().setUp()
        wp, carbon = self.wp, self.carbon
        self.dense = self.keep(carbon.Dense(self.system, NX, NY, NZ))
        self.u = self.keep(self.dense.new_field(1, dtype=wp.float32))

    def _arrays(self, shape, dtype):
        wp = self.wp
        return [wp.zeros(shape, dtype=dtype, device=f"cuda:{g}") for g in range(self.n_gpus)]

    def test_per_gpu_arrays(self) -> None:
        wp = self.wp
        dst = self._arrays((NX, NY, NZ), wp.float32)
        counts = self._arrays(1, wp.int32)
        with self.scatter(self.u, dst, counts) as k:
            k.run()
        wp.synchronize()
        x, y, z = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
        combined = sum(d.numpy() for d in dst)
        np.testing.assert_array_equal(combined, (x + 10 * y + 100 * z).astype(np.float32))
        per_gpu = [int(c.numpy()[0]) for c in counts]
        self.assertEqual(sum(per_gpu), NX * NY * NZ)
        self.assertTrue(all(c > 0 for c in per_gpu))

    def test_single_array(self) -> None:
        wp = self.wp
        dst = wp.zeros((NX, NY, NZ), dtype=wp.float32, device="cuda:0")
        count = wp.zeros(1, dtype=wp.int32, device="cuda:0")
        if self.n_gpus > 1:
            with self.assertRaisesRegex(ValueError, "one array per GPU"):
                self.scatter(self.u, dst, count)
            return
        with self.scatter(self.u, dst, count) as k:
            k.run()
        wp.synchronize()
        self.assertEqual(int(count.numpy()[0]), NX * NY * NZ)

    def test_rules(self) -> None:
        wp = self.wp
        dst = self._arrays((NX, NY, NZ), wp.float32)
        with self.assertRaisesRegex(TypeError, "wp.array"):
            self.scatter(self.u, dst, [1])
        with self.assertRaisesRegex(ValueError, "per-GPU arrays for"):
            self.scatter(self.u, dst, [wp.zeros(1, dtype=wp.int32, device="cuda:0")] * (self.n_gpus + 1))
        with self.assertRaisesRegex(TypeError, "share dtype"):
            self.scatter(
                self.u,
                dst,
                [wp.zeros(1, dtype=wp.int32, device="cuda:0"), wp.zeros((1, 1), dtype=wp.int32, device="cuda:0")],
            )


if __name__ == "__main__":
    unittest.main()
