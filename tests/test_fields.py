#!/usr/bin/env python3
"""Field fill / copy / host gather / VTI export on Dense, Block and Mgrid."""

import os
import tempfile
import unittest
from typing import Any

from _carbon_case import CarbonCase

NX, NY, NZ = 6, 5, 8
BX, BY, BZ = 16, 16, 16
MX, MY, MZ = 16, 16, 32


class CarbonFields(CarbonCase):
    def test_dense_fill_copy_and_readback(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        dense = self.keep(carbon.Dense(self.system, NX, NY, NZ, halo_radius=1))
        a = self.keep(dense.new_field(2, dtype=wp.float32))
        b = self.keep(dense.new_field(2, dtype=wp.float32))

        a.fill_run(3.5)
        np.testing.assert_array_equal(a.to_numpy(), np.full((2, NX, NY, NZ), 3.5, dtype=np.float32))
        a.zero_run()
        np.testing.assert_array_equal(a.to_numpy(), np.zeros((2, NX, NY, NZ), dtype=np.float32))

        @carbon.kernel
        def seed(loader, f):
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                base = wp.float32(
                    carbon.ops.get_x(g) + 100 * carbon.ops.get_y(g) + 10000 * carbon.ops.get_z(g)
                )
                fh.write(idx, 0, base)
                fh.write(idx, 1, base + wp.float32(1000000.0))

        with seed(a) as k:
            k.run()
        xs = np.arange(NX).reshape(NX, 1, 1)
        ys = np.arange(NY).reshape(1, NY, 1)
        zs = np.arange(NZ).reshape(1, 1, NZ)
        expected0 = (xs + 100 * ys + 10000 * zs).astype(np.float32)
        expected = np.stack([expected0, expected0 + 1000000.0], axis=0)
        np.testing.assert_array_equal(a.to_numpy(), expected)

        b.copy_from_run(a)
        np.testing.assert_array_equal(b.to_numpy(), expected)

        a.update_host()
        np.testing.assert_array_equal(a._host_mirror, expected)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "field.vti")
            a.export_vti(path, "u")
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            self.assertIn(f'WholeExtent="0 {NX - 1} 0 {NY - 1} 0 {NZ - 1}"', text)
            self.assertIn('Name="u"', text)
            self.assertIn('NumberOfComponents="2"', text)
            payload = text.split('format="ascii">')[1].split("</DataArray>")[0].split()
            vals = np.array([float(v) for v in payload], dtype=np.float32)
            expected_flat = np.transpose(expected, (3, 2, 1, 0)).reshape(-1)
            np.testing.assert_array_equal(vals, expected_flat)

        other = self.keep(dense.new_field(3, dtype=wp.float32))
        with self.assertRaises(ValueError):
            a.copy_from_run(other)

    def test_fields_of_another_grid_are_rejected(self) -> None:
        carbon, wp = self.carbon, self.wp
        dense_a = self.keep(carbon.Dense(self.system, NX, NY, NZ))
        dense_b = self.keep(carbon.Dense(self.system, NX, NY, NZ))
        a = self.keep(dense_a.new_field(1, dtype=wp.float32))
        b = self.keep(dense_b.new_field(1, dtype=wp.float32))

        @carbon.kernel
        def copy(loader, dst, src):
            dh = loader.write(dst)
            sh = loader.read(src)

            @loader.compute
            def body(idx: Any):
                dh.write(idx, 0, sh.read(idx, 0))

        with self.assertRaisesRegex(ValueError, "different Dense"):
            copy(a, b)

    def test_block_fill_and_readback(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        block = self.keep(carbon.Block(self.system, BX, BY, BZ))
        a = self.keep(block.new_field(2, dtype=wp.float32))
        b = self.keep(block.new_field(2, dtype=wp.float32))

        @carbon.kernel
        def fill_block(loader, f, value: float):
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                for c in range(2):
                    fh.write(idx, c, wp.float32(value))

        @carbon.kernel
        def copy_block(loader, dst, src):
            dh = loader.write(dst)
            sh = loader.read(src)

            @loader.compute
            def body(idx: Any):
                for c in range(2):
                    dh.write(idx, c, sh.read(idx, c))

        with fill_block(a, 4.0) as k:
            k.run()
        np.testing.assert_array_equal(a.to_numpy(), np.full((2, BX, BY, BZ), 4.0, dtype=np.float32))
        with fill_block(b, 0.0) as k:
            k.run()
        with copy_block(b, a) as k:
            k.run()
        np.testing.assert_array_equal(b.to_numpy(), a.to_numpy())

    def test_mgrid_fill_copy_and_readback(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        mgrid = self.keep(carbon.Mgrid(self.system, MX, MY, MZ, depth=2, ref_factor=2))
        a = self.keep(mgrid.new_field(2, dtype=wp.float32))
        b = self.keep(mgrid.new_field(2, dtype=wp.float32))
        for level in range(2):
            a.fill_run(level, 2.5)
            arr = a.to_numpy(level)
            ex, ey, ez = mgrid.level_extent(level)
            self.assertEqual(arr.shape, (2, ex, ey, ez))
            np.testing.assert_array_equal(arr, np.full(arr.shape, 2.5, dtype=np.float32))
            a.zero_run(level)
            np.testing.assert_array_equal(a.to_numpy(level), np.zeros(arr.shape, dtype=np.float32))
            a.fill_run(level, 1.0 + level)
            b.copy_from_run(level, a)
            np.testing.assert_array_equal(b.to_numpy(level), a.to_numpy(level))
            a.update_host(level)
            with tempfile.TemporaryDirectory() as td:
                path = os.path.join(td, f"L{level}.vti")
                a.export_vti(path, level, "u")
                with open(path, encoding="utf-8") as fh:
                    text = fh.read()
                self.assertIn(f'WholeExtent="0 {ex - 1} 0 {ey - 1} 0 {ez - 1}"', text)

        other = self.keep(mgrid.new_field(3, dtype=wp.float32))
        with self.assertRaises(ValueError):
            a.copy_from_run(0, other)


if __name__ == "__main__":
    unittest.main()
