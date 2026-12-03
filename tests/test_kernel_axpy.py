#!/usr/bin/env python3
"""axpy through generated parameterized kernels."""

import unittest
from typing import Any

from _carbon_case import CarbonCase

NC = 2


class CarbonKernelAxpy(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @carbon.kernel
        def seed(loader, x, y):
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
        def axpy(loader, x, y, a: float):
            xh = loader.read(x)
            yh = loader.read_write(y)

            @loader.compute
            def body(idx: Any):
                for c in range(NC):
                    yh.write(idx, c, a * xh.read(idx, c) + yh.read(idx, c))

        cls.seed = staticmethod(seed)
        cls.axpy = staticmethod(axpy)

    def setUp(self) -> None:
        super().setUp()
        wp, carbon = self.wp, self.carbon
        self.grid = self.keep(carbon.Dense(self.system, 32, 24, 16))
        self.x = self.keep(self.grid.new_field(NC, dtype=wp.float32))
        self.y = self.keep(self.grid.new_field(NC, dtype=wp.float32))
        with self.seed(self.x, self.y) as k:
            k.run()

    def _expect(self, runs: int, a: float):
        xs, ys = self.x.to_numpy(), self.y.to_numpy()
        err = float(abs(ys - (1.0 + runs * a * xs)).max())
        self.assertLess(err, 1e-3)

    def test_direct_run(self) -> None:
        with self.axpy(self.x, self.y, 2.0) as k:
            k.run()
            k.run()
        self._expect(2, 2.0)

    def test_skeleton_run(self) -> None:
        carbon = self.carbon
        k = self.keep(self.axpy(self.x, self.y, 2.0))
        for occ in (carbon.OCC.none(), carbon.OCC.standard()):
            skeleton = carbon.Skeleton(self.system)
            skeleton.sequence("axpy", [k], occ=occ)
            skeleton.run()
            skeleton.delete()
        self._expect(2, 2.0)

    def test_generated_module(self) -> None:
        with self.axpy(self.x, self.y, 2.0) as k:
            source = k.source_path.read_text()
        self.assertIn("def entry(_carbon_span: _T_span, xh: _T_xh, yh: _T_yh):", source)
        self.assertIn("def make(_carbon_opts, _carbon_key, _T_span, _T_xh, _T_yh, NC, a):", source)
        self.assertNotIn("2.0", source)

    def test_compile_and_memo(self) -> None:
        stats = self.carbon.codegen.stats
        k1 = self.keep(self.axpy(self.x, self.y, 5.0))
        compiles = stats["compiles"]
        hits = stats["memo_hits"]

        k2 = self.keep(self.axpy(self.x, self.y, 5.0))
        self.assertEqual(stats["compiles"], compiles)
        self.assertEqual(stats["memo_hits"], hits + 1)
        self.assertIs(k2.generated.kernel, k1.generated.kernel)

        k3 = self.keep(self.axpy(self.x, self.y, 7.0))
        self.assertEqual(stats["compiles"], compiles + 1)
        self.assertEqual(k3.source_path, k1.source_path)
        self.assertIsNot(k3.generated.kernel, k1.generated.kernel)

        k1.run()
        k3.run()
        xs, ys = self.x.to_numpy(), self.y.to_numpy()
        self.assertLess(float(abs(ys - (1.0 + 12.0 * xs)).max()), 1e-3)

    def test_handle_alias(self) -> None:
        carbon, wp = self.carbon, self.wp

        @carbon.kernel
        def scale_in_place(loader, y, through_alias: bool):
            yh = loader.read_write(y)
            dst = yh if through_alias else None

            @loader.compute
            def body(idx: Any):
                for c in range(NC):
                    dst.write(idx, c, wp.float32(3.0) * yh.read(idx, c))

        with scale_in_place(self.y, True) as k:
            k.run()
            (param,) = k.generated.arg_names
            alias = ({"dst", "yh"} - {param}).pop()
            self.assertIn(f"        {alias} = {param}\n", k.source_path.read_text())
        self.assertEqual(float(abs(self.y.to_numpy() - 3.0).max()), 0.0)

    def test_one_module_for_all_gpus(self) -> None:
        with self.axpy(self.x, self.y, 2.0) as k:
            self.assertEqual(sorted(k.generated.path_by_device), sorted(self.system.devices))


if __name__ == "__main__":
    unittest.main()
