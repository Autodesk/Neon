#!/usr/bin/env python3
"""carbon kernels over multires (Mgrid) grids."""

import unittest
from typing import Any

from _carbon_case import CarbonCase

MX, MY, MZ = 16, 16, 32


class CarbonKernelMgrid(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @carbon.kernel
        def seed(loader, f, level: int):
            loader.set_grid(f.get_grid(), level=level)
            fh = loader.write(f)
            # global_idx is in finest-level coordinates; the reference is level-local.
            scale = 2**level

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                x = carbon.ops.get_x(g) // scale
                y = carbon.ops.get_y(g) // scale
                z = carbon.ops.get_z(g) // scale
                fh.write(idx, 0, wp.float32(x + 100 * y + 10000 * z + 1000000 * level))

        @carbon.kernel
        def pull_parent(loader, f, out):
            loader.set_grid(f.get_grid(), level=0)
            fh = loader.read(f, parent=True)
            oh = loader.write(out)

            @loader.compute
            def body(idx: Any):
                oh.write(idx, 0, fh.read_parent(idx, 0))

        @carbon.kernel
        def restrict(loader, f, out):
            loader.set_grid(f.get_grid(), level=1)
            fh = loader.read(f, child=True)
            oh = loader.write(out)

            @loader.compute
            def body(idx: Any):
                s = wp.float32(0.0)
                if fh.has_child(idx):
                    for ox in range(2):
                        for oy in range(2):
                            for oz in range(2):
                                s += fh.read_child(idx, ox, oy, oz, 0)
                oh.write(idx, 0, s)

        @carbon.kernel
        def lbm_ops(loader, f, out):
            loader.set_grid(f.get_grid(), level=0)
            fh = loader.read(f, parent=True)
            oh = loader.write(out)

            @loader.compute
            def body(idx: Any):
                zero = carbon.ops.ngh_idx(wp.int8(0), wp.int8(0), wp.int8(0))
                ok = bool(False)
                coarse = fh.lbm_read_coarser_ngh(idx, zero, 0, wp.float32(-1.0), ok)
                flags = wp.where(fh.has_parent(idx), 1.0, 0.0) + wp.where(fh.has_child(idx), 10.0, 0.0)
                oh.write(idx, 0, wp.where(ok, coarse - fh.read_parent(idx, 0), wp.float32(-7.0)) + flags)

        @carbon.kernel
        def z_plus(loader, f, out, level: int):
            loader.set_grid(f.get_grid(), level=level)
            fh = loader.read_stencil(f)
            oh = loader.write(out)

            @loader.compute
            def body(idx: Any):
                oh.write(idx, 0, fh.read_ngh(idx, 0, 0, 1, 0, wp.float32(-1.0)))

        cls.z_plus = staticmethod(z_plus)
        cls.seed = staticmethod(seed)
        cls.pull_parent = staticmethod(pull_parent)
        cls.restrict = staticmethod(restrict)
        cls.lbm_ops = staticmethod(lbm_ops)

    def setUp(self) -> None:
        super().setUp()
        wp, carbon = self.wp, self.carbon
        self.mgrid = self.keep(carbon.Mgrid(self.system, MX, MY, MZ, depth=2, ref_factor=2))
        self.f = self.keep(self.mgrid.new_field(1, dtype=wp.float32))
        self.out = self.keep(self.mgrid.new_field(1, dtype=wp.float32))
        for level in range(2):
            with self.seed(self.f, level) as k:
                k.run()

    def _level_reference(self, level: int):
        np = self.np
        ex, ey, ez = self.mgrid.level_extent(level)
        x, y, z = np.meshgrid(np.arange(ex), np.arange(ey), np.arange(ez), indexing="ij")
        return (x + 100 * y + 10000 * z + 1000000 * level).astype(np.float32)

    def test_global_idx_is_finest_level(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np

        @carbon.kernel
        def stamp_x(loader, f, level: int):
            loader.set_grid(f.get_grid(), level=level)
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                fh.write(idx, 0, wp.float32(carbon.ops.get_x(fh.global_idx(idx))))

        with stamp_x(self.out, 1) as k:
            k.run()
        ex, ey, ez = self.mgrid.level_extent(1)
        ref = np.broadcast_to((2 * np.arange(ex, dtype=np.float32))[:, None, None], (ex, ey, ez))
        np.testing.assert_array_equal(self.out.to_numpy(1)[0], ref)

    def test_has_child_is_per_voxel(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        # The refined 8^3 box sits inside one finer brick that spans the whole domain, so
        # only voxels over the box may report a child. As with XLB's mesher, the coarse mask
        # leaves the refined region out: parent activation brings back the coarse [2, 6)^3
        # and overlap culling removes its fully-refined core [3, 5)^3.
        system = self.keep(carbon.System(self.gate, devices=[0]))
        coarse = np.ones((8, 8, 8), np.int32)
        coarse[2:6, 2:6, 2:6] = 0
        mgrid = self.keep(
            carbon.Mgrid(
                system,
                16,
                16,
                16,
                sparsity_pattern_list=[np.ones((8, 8, 8), np.int32), coarse],
                sparsity_pattern_origins=[(4, 4, 4), (0, 0, 0)],
            )
        )
        out = self.keep(mgrid.new_field(1, dtype=wp.float32))

        @carbon.kernel
        def mark_children(loader, f):
            loader.set_grid(f.get_grid(), level=1)
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                v = wp.float32(0.0)
                if fh.has_child(idx):
                    v = wp.float32(1.0)
                fh.write(idx, 0, v)

        with mark_children(out) as k:
            k.run()
        ref = np.zeros((8, 8, 8), np.float32)
        ref[2:6, 2:6, 2:6] = 1.0
        ref[3:5, 3:5, 3:5] = 0.0
        np.testing.assert_array_equal(out.to_numpy(1)[0], ref)

    def test_seed_levels(self) -> None:
        for level in range(2):
            self.assertEqual(float(abs(self.f.to_numpy(level)[0] - self._level_reference(level)).max()), 0.0)

    def test_pull_parent(self) -> None:
        with self.pull_parent(self.f, self.out) as k:
            k.run()
        coarse = self._level_reference(1)
        ref = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
        self.assertEqual(float(abs(self.out.to_numpy(0)[0] - ref).max()), 0.0)

    def test_restrict(self) -> None:
        with self.restrict(self.f, self.out) as k:
            k.run()
        fine = self._level_reference(0).astype(self.np.float64)
        ref = fine.reshape(MX // 2, 2, MY // 2, 2, MZ // 2, 2).sum(axis=(1, 3, 5))
        self.assertEqual(float(abs(self.out.to_numpy(1)[0] - ref).max()), 0.0)

    def test_lbm_ops(self) -> None:
        with self.lbm_ops(self.f, self.out) as k:
            k.run()
        self.assertEqual(float(abs(self.out.to_numpy(0)[0] - 1.0).max()), 0.0)

    def test_has_finer_ngh_and_store(self) -> None:
        # has_finer_ngh asks whether a neighbour cell itself has children, so it is a
        # coarse-level query. On a fully refined grid every interior coarse neighbour
        # reports true; mres_lbm_store_op is a fine-level smoke (compile + run).
        carbon, wp = self.carbon, self.wp
        flags = self.keep(self.mgrid.new_field(1, dtype=wp.float32))

        @carbon.kernel
        def probe_coarse(loader, f, out):
            loader.set_grid(f.get_grid(), level=1)
            fh = loader.read(f, child=True)
            oh = loader.write(out)

            @loader.compute
            def body(idx: Any):
                px = carbon.ops.ngh_idx(wp.int8(1), wp.int8(0), wp.int8(0))
                oh.write(idx, 0, wp.where(fh.has_finer_ngh(idx, px), 1.0, 0.0))

        @carbon.kernel
        def store_fine(loader, f):
            loader.set_grid(f.get_grid(), level=0)
            fh = loader.read_write(f, parent=True)

            @loader.compute
            def body(idx: Any):
                px = carbon.ops.ngh_idx(wp.int8(1), wp.int8(0), wp.int8(0))
                fh.mres_lbm_store_op(idx, 0, px, wp.float32(0.0))

        with probe_coarse(self.f, flags) as k:
            k.run()
        got = flags.to_numpy(1)[0]
        self.assertTrue(bool((got[:-1] == 1.0).all()))
        self.assertTrue(bool((got[-1] == 0.0).all()))
        with store_fine(self.f) as k:
            k.run()

    def test_multi_component_parent_child(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        f = self.keep(self.mgrid.new_field(3, dtype=wp.float32))
        out = self.keep(self.mgrid.new_field(3, dtype=wp.float32))

        @carbon.kernel
        def seed_comp(loader, field, level: int):
            loader.set_grid(field.get_grid(), level=level)
            fh = loader.write(field)
            scale = 2**level

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                x = carbon.ops.get_x(g) // scale
                y = carbon.ops.get_y(g) // scale
                z = carbon.ops.get_z(g) // scale
                for c in range(3):
                    fh.write(idx, c, wp.float32(level * 1000000 + c * 100000 + x + 100 * y + 10000 * z))

        @carbon.kernel
        def pull_all(loader, field, result):
            loader.set_grid(field.get_grid(), level=0)
            fh = loader.read(field, parent=True)
            oh = loader.write(result)

            @loader.compute
            def body(idx: Any):
                for c in range(3):
                    oh.write(idx, c, fh.read_parent(idx, c))

        @carbon.kernel
        def restrict_all(loader, field, result):
            loader.set_grid(field.get_grid(), level=1)
            fh = loader.read(field, child=True)
            oh = loader.write(result)

            @loader.compute
            def body(idx: Any):
                for c in range(3):
                    s = wp.float32(0.0)
                    if fh.has_child(idx):
                        for ox in range(2):
                            for oy in range(2):
                                for oz in range(2):
                                    s += fh.read_child(idx, ox, oy, oz, c)
                    oh.write(idx, c, s)

        for level in range(2):
            with seed_comp(f, level) as k:
                k.run()
        with pull_all(f, out) as k:
            k.run()
        coarse = f.to_numpy(1)
        for c in range(3):
            ref = coarse[c].repeat(2, 0).repeat(2, 1).repeat(2, 2)
            np.testing.assert_array_equal(out.to_numpy(0)[c], ref)
        with restrict_all(f, out) as k:
            k.run()
        fine = f.to_numpy(0).astype(np.float64)
        for c in range(3):
            ref = fine[c].reshape(MX // 2, 2, MY // 2, 2, MZ // 2, 2).sum(axis=(1, 3, 5))
            self.assertEqual(float(abs(out.to_numpy(1)[c] - ref).max()), 0.0)

    def test_dtypes_parent_child(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        cases = (
            (wp.float64, np.float64),
            (wp.int32, np.int32),
            (wp.int64, np.int64),
            (wp.uint8, np.uint8),
        )
        for dtype, np_dtype in cases:
            with self.subTest(dtype=dtype):
                f = self.keep(self.mgrid.new_field(1, dtype=dtype))
                out = self.keep(self.mgrid.new_field(1, dtype=dtype))

                @carbon.kernel
                def seed_typed(loader, field, level: int):
                    loader.set_grid(field.get_grid(), level=level)
                    fh = loader.write(field)
                    scale = 2**level

                    @loader.compute
                    def body(idx: Any):
                        g = fh.global_idx(idx)
                        x = carbon.ops.get_x(g) // scale
                        y = carbon.ops.get_y(g) // scale
                        z = carbon.ops.get_z(g) // scale
                        fh.write(idx, 0, dtype(x + 100 * y + 10000 * z + 1000000 * level))

                @carbon.kernel
                def pull(loader, field, result):
                    loader.set_grid(field.get_grid(), level=0)
                    fh = loader.read(field, parent=True)
                    oh = loader.write(result)

                    @loader.compute
                    def body(idx: Any):
                        oh.write(idx, 0, fh.read_parent(idx, 0))

                @carbon.kernel
                def first_child(loader, field, result):
                    loader.set_grid(field.get_grid(), level=1)
                    fh = loader.read(field, child=True)
                    oh = loader.write(result)

                    @loader.compute
                    def body(idx: Any):
                        oh.write(idx, 0, fh.read_child(idx, 0, 0, 0, 0))

                for level in range(2):
                    with seed_typed(f, level) as k:
                        k.run()
                for level in range(2):
                    np.testing.assert_array_equal(f.to_numpy(level)[0], self._level_reference(level).astype(np.int64).astype(np_dtype))
                fine = self._level_reference(0).astype(np.int64).astype(np_dtype)
                coarse = self._level_reference(1).astype(np.int64).astype(np_dtype)
                with pull(f, out) as k:
                    k.run()
                np.testing.assert_array_equal(out.to_numpy(0)[0], coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2))
                with first_child(f, out) as k:
                    k.run()
                np.testing.assert_array_equal(out.to_numpy(1)[0], fine[::2, ::2, ::2])

    def test_sparse_construction(self) -> None:
        np, carbon, wp = self.np, self.carbon, self.wp
        n = 32
        ref = self.keep(carbon.Mgrid(self.system, n, n, n, depth=2, ref_factor=2))
        ref_field = self.keep(ref.new_field(1, dtype=wp.float32))
        ref_field.fill_run(0, 7.0)
        full_l0 = int(np.count_nonzero(ref_field.to_numpy(0) == np.float32(7.0)))
        self.assertEqual(full_l0, n * n * n)

        masks_full = [np.ones((n, n, n), dtype=np.int32), np.ones((n // 2, n // 2, n // 2), dtype=np.int32)]
        sfull = self.keep(carbon.Mgrid(self.system, n, n, n, ref_factor=2, sparsity_pattern_list=masks_full))
        sfull_field = self.keep(sfull.new_field(1, dtype=wp.float32))
        sfull_field.fill_run(0, 7.0)
        self.assertEqual(int(np.count_nonzero(sfull_field.to_numpy(0) == np.float32(7.0))), full_l0)

        half = n // 2
        m0 = np.zeros((n, n, n), dtype=np.int32)
        m0[0:half, :, :] = 1
        sparse = self.keep(
            carbon.Mgrid(self.system, n, n, n, ref_factor=2, sparsity_pattern_list=[m0, np.ones((n // 2, n // 2, n // 2), dtype=np.int32)])
        )
        sp_field = self.keep(sparse.new_field(1, dtype=wp.float32))
        sp_field.fill_run(0, 7.0)
        got = int(np.count_nonzero(sp_field.to_numpy(0) == np.float32(7.0)))
        self.assertEqual(got, half * n * n)
        arr = sp_field.to_numpy(0)
        self.assertEqual(arr[0, 0, 0, 0], np.float32(7.0))
        self.assertEqual(arr[0, n - 1, 0, 0], np.float32(0.0))

    def test_parent_access_orders_kernels(self) -> None:
        carbon = self.carbon
        seed_coarse = self.keep(self.seed(self.f, 1))
        independent = self.keep(self.seed(self.out, 0))
        pull = self.keep(self.pull_parent(self.f, self.out))
        tokens = [(h.levels, h.mode.name) for h in pull.handles]
        self.assertEqual(tokens, [([0, 1], "Read"), ([0], "Write")])

        skeleton = carbon.Skeleton(self.system)
        skeleton.sequence("independent", [seed_coarse, independent])
        self.assertEqual(len(set(skeleton.kernel_streams())), 2)
        skeleton.delete()

        skeleton = carbon.Skeleton(self.system)
        skeleton.sequence("dependent", [seed_coarse, pull])
        self.assertEqual(len(set(skeleton.kernel_streams())), 1)
        skeleton.run()
        skeleton.delete()
        coarse = self._level_reference(1)
        ref = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
        self.assertEqual(float(abs(self.out.to_numpy(0)[0] - ref).max()), 0.0)

    def test_level_stencil_through_skeleton(self) -> None:
        np, carbon = self.np, self.carbon
        for level in range(2):
            kernel = self.keep(self.z_plus(self.f, self.out, level))
            skeleton = carbon.Skeleton(self.system)
            skeleton.sequence("z_plus", [kernel], occ=carbon.OCC.standard())
            skeleton.run()
            self.assertEqual(skeleton.inserted_halo_count(), 1)
            skeleton.delete()
            ref = self._level_reference(level)
            expected = np.concatenate([ref[:, :, 1:], np.full_like(ref[:, :, :1], -1.0)], axis=2)
            got = self.out.to_numpy(level)[0]
            bad = np.argwhere(got != expected)
            self.assertEqual(
                len(bad),
                0,
                f"level {level}: {len(bad)} bad, z planes {np.unique(bad[:, 2]).tolist()}, "
                f"first {bad[:3].tolist()} got {[float(got[tuple(b)]) for b in bad[:3]]} "
                f"exp {[float(expected[tuple(b)]) for b in bad[:3]]}",
            )

    def test_rules(self) -> None:
        carbon = self.carbon

        @carbon.kernel
        def no_level(loader, f):
            loader.read(f)

            @loader.compute
            def body(idx: Any):
                pass

        @carbon.kernel
        def coarsest_parent(loader, f):
            loader.set_grid(f.get_grid(), level=1)
            loader.read(f, parent=True)

            @loader.compute
            def body(idx: Any):
                pass

        @carbon.kernel
        def finest_child(loader, f):
            loader.set_grid(f.get_grid(), level=0)
            loader.read(f, child=True)

            @loader.compute
            def body(idx: Any):
                pass

        with self.assertRaisesRegex(RuntimeError, "level="):
            no_level(self.f)
        with self.assertRaisesRegex(ValueError, "no parent"):
            coarsest_parent(self.f)
        with self.assertRaisesRegex(ValueError, "no child"):
            finest_child(self.f)
        with self.assertRaisesRegex(ValueError, "out of range"):
            carbon.Loader().set_grid(self.mgrid, level=2)


if __name__ == "__main__":
    unittest.main()
