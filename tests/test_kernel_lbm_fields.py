#!/usr/bin/env python3
"""LBM-shaped fields on Block and Mgrid: uint8 masks and 19/27-component populations."""

import unittest
from typing import Any

from _carbon_case import CarbonCase

MX, MY, MZ = 16, 16, 32
Q = 19


class CarbonLbmFields(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @carbon.kernel
        def stamp(loader, f, mask, level: int):
            loader.set_grid(f.get_grid(), level=level)
            fh = loader.write(f)
            mh = loader.write(mask)

            scale = 2**level

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                x = carbon.ops.get_x(g) // scale
                z = carbon.ops.get_z(g) // scale
                for c in range(Q):
                    fh.write(idx, c, wp.float32(x + 100 * c + 10000 * level))
                    mh.write(idx, c, wp.uint8((z + c) % 7))

        @carbon.kernel
        def z_plus_mask(loader, mask, out, level: int):
            loader.set_grid(mask.get_grid(), level=level)
            mh = loader.read_stencil(mask)
            oh = loader.write(out)

            @loader.compute
            def body(idx: Any):
                oh.write(idx, 0, mh.read_ngh(idx, 0, 0, 1, Q - 1, wp.uint8(255)))

        cls.stamp = staticmethod(stamp)
        cls.z_plus_mask = staticmethod(z_plus_mask)

    def _mgrid_fields(self):
        wp, carbon = self.wp, self.carbon
        mgrid = self.keep(carbon.Mgrid(self.system, MX, MY, MZ, depth=2, ref_factor=2))
        f = self.keep(mgrid.new_field(Q, dtype=wp.float32))
        mask = self.keep(mgrid.new_field(Q, dtype=wp.uint8))
        for level in range(2):
            with self.stamp(f, mask, level) as k:
                k.run()
        return mgrid, f, mask

    def _mask_reference(self, mgrid, level):
        np = self.np
        ex, ey, ez = mgrid.level_extent(level)
        z = np.broadcast_to(np.arange(ez), (ex, ey, ez))
        return np.stack([((z + c) % 7).astype(np.uint8) for c in range(Q)])

    def test_mgrid_q19_and_uint8(self) -> None:
        np = self.np
        mgrid, f, mask = self._mgrid_fields()
        for level in range(2):
            ex, ey, ez = mgrid.level_extent(level)
            x = np.broadcast_to(np.arange(ex)[:, None, None], (ex, ey, ez))
            ref_f = np.stack([(x + 100 * c + 10000 * level).astype(np.float32) for c in range(Q)])
            got_mask = mask.to_numpy(level)
            self.assertEqual(got_mask.dtype, np.uint8)
            np.testing.assert_array_equal(f.to_numpy(level), ref_f)
            np.testing.assert_array_equal(got_mask, self._mask_reference(mgrid, level))

    def test_mgrid_uint8_halo(self) -> None:
        np, carbon = self.np, self.carbon
        mgrid, _, mask = self._mgrid_fields()
        out = self.keep(mgrid.new_field(1, dtype=self.wp.uint8))
        for level in range(2):
            kernel = self.keep(self.z_plus_mask(mask, out, level))
            skeleton = carbon.Skeleton(self.system)
            skeleton.sequence("z_plus_mask", [kernel], occ=carbon.OCC.standard())
            skeleton.run()
            skeleton.delete()
            last = self._mask_reference(mgrid, level)[Q - 1]
            expected = np.concatenate([last[:, :, 1:], np.full_like(last[:, :, :1], 255)], axis=2)
            np.testing.assert_array_equal(out.to_numpy(level)[0], expected)

    def test_mgrid_uint8_fill_copy(self) -> None:
        np = self.np
        mgrid, _, mask = self._mgrid_fields()
        other = self.keep(mgrid.new_field(Q, dtype=self.wp.uint8))
        for level in range(2):
            other.fill_run(level, 3)
            np.testing.assert_array_equal(other.to_numpy(level), np.full_like(mask.to_numpy(level), 3))
            other.copy_from_run(level, mask)
            np.testing.assert_array_equal(other.to_numpy(level), mask.to_numpy(level))

    def test_block_q27_uint8(self) -> None:
        np, wp, carbon = self.np, self.wp, self.carbon
        block = self.keep(carbon.Block(self.system, 24, 16, 40))
        mask = self.keep(block.new_field(27, dtype=wp.uint8))

        @carbon.kernel
        def stamp_block(loader, m):
            mh = loader.write(m)

            @loader.compute
            def body(idx: Any):
                for c in range(27):
                    mh.write(idx, c, wp.uint8(c + 200))

        with stamp_block(mask) as k:
            k.run()
        got = mask.to_numpy()
        self.assertEqual(got.shape, (27, 24, 16, 40))
        np.testing.assert_array_equal(
            got, np.broadcast_to(np.arange(200, 227, dtype=np.uint8)[:, None, None, None], got.shape)
        )

    def test_uint8_has_no_lbm_store(self) -> None:
        self.assertFalse(hasattr(self.carbon.warp_types.CarbonMgridPartitionU8, "mres_lbm_store_op"))


if __name__ == "__main__":
    unittest.main()
