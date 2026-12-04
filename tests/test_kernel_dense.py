#!/usr/bin/env python3
"""carbon kernels over Dense grids: dtypes, components, neighbour validity."""

import unittest
from typing import Any

from _carbon_case import CarbonCase

NX, NY, NZ = 8, 6, 10


class CarbonKernelDense(CarbonCase):
    def test_stencil_halo_guard_and_radius(self) -> None:
        carbon, wp = self.carbon, self.wp

        @carbon.kernel
        def z_plus_one(loader, f, out):
            fh = loader.read_stencil(f)
            oh = loader.write(out)

            @loader.compute
            def body(idx: Any):
                ok = bool(False)
                val = fh.read_ngh(
                    idx, carbon.ops.ngh_idx(wp.int8(0), wp.int8(0), wp.int8(1)), 0, wp.float32(-1.0), ok
                )
                oh.write(idx, 0, wp.where(ok, val, wp.float32(0.0)))

        system1 = self.keep(self.carbon.System(self.gate, devices=[0]))
        dense = self.keep(carbon.Dense(system1, NX, NY, NZ))
        field = self.keep(dense.new_field(1, dtype=wp.float32))
        out = self.keep(dense.new_field(1, dtype=wp.float32))
        self.keep(z_plus_one(field, out))

        if self.n_gpus < 2:
            return

        system2 = self.keep(self.carbon.System(self.gate, devices=[0, 1]))
        dense_no_halo = self.keep(carbon.Dense(system2, NX, NY, NZ))
        in0 = self.keep(dense_no_halo.new_field(1, dtype=wp.float32))
        out0 = self.keep(dense_no_halo.new_field(1, dtype=wp.float32))
        with self.assertRaisesRegex(ValueError, "needs a z halo"):
            self.keep(z_plus_one(in0, out0))

        dense_halo1 = self.keep(carbon.Dense(system2, NX, NY, NZ, halo_radius=1))
        in1 = self.keep(dense_halo1.new_field(1, dtype=wp.float32))
        out1 = self.keep(dense_halo1.new_field(1, dtype=wp.float32))
        self.keep(z_plus_one(in1, out1))

        dense_halo2 = self.keep(carbon.Dense(system2, NX, NY, NZ, halo_radius=2))
        self.assertEqual(int(dense_halo2.get_span(0).span.halo_z), 2)

    def test_dtype_roundtrip(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        dense = self.keep(carbon.Dense(self.system, NX, NY, NZ))
        cases = (
            (wp.float32, np.float32, 1),
            (wp.float64, np.float64, 1),
            (wp.int32, np.int32, 1),
            (wp.int64, np.int64, 1),
            (wp.uint8, np.uint8, 1),
            (wp.float32, np.float32, 3),
            (wp.uint8, np.uint8, 3),
        )
        for dtype, np_dtype, ncomp in cases:
            with self.subTest(dtype=dtype, ncomp=ncomp):
                field = self.keep(dense.new_field(ncomp, dtype=dtype))

                @carbon.kernel
                def stamp(loader, f, components: int):
                    fh = loader.write(f)

                    @loader.compute
                    def body(idx: Any):
                        g = fh.global_idx(idx)
                        base = carbon.ops.get_x(g) + 10 * carbon.ops.get_y(g) + 100 * carbon.ops.get_z(g)
                        for c in range(components):
                            fh.write(idx, c, dtype(base + c))

                with stamp(field, ncomp) as k:
                    k.run()
                x, y, z = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
                base = (x + 10 * y + 100 * z).astype(np_dtype)
                got = field.to_numpy()
                for c in range(ncomp):
                    np.testing.assert_array_equal(got[c], base + np_dtype(c))

    def test_neighbour_offset_forms(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        dense = self.keep(carbon.Dense(self.system, NX, NY, NZ, halo_radius=1))
        field = self.keep(dense.new_field(1, dtype=wp.float32))
        nbr = self.keep(dense.new_field(1, dtype=wp.float32))
        valid = self.keep(dense.new_field(1, dtype=wp.int32))

        @carbon.kernel
        def seed(loader, f):
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                fh.write(idx, 0, wp.float32(carbon.ops.get_x(g)))

        @carbon.kernel
        def plus_x(loader, f, out, ok_out):
            fh = loader.read_stencil(f)
            oh = loader.write(out)
            vh = loader.write(ok_out)

            @loader.compute
            def body(idx: Any):
                # Offset form (ox,oy,oz) and packed ngh_idx form must agree.
                a = fh.read_ngh(idx, 1, 0, 0, 0, wp.float32(-1.0))
                ngh = carbon.ops.ngh_idx(wp.int8(1), wp.int8(0), wp.int8(0))
                ok = bool(False)
                b = fh.read_ngh(idx, ngh, 0, wp.float32(-1.0), ok)
                oh.write(idx, 0, wp.where(a == b, a, wp.float32(-99.0)))
                vh.write(idx, 0, wp.where(ok, 1, 0))

        with seed(field) as k:
            k.run()
        k = self.keep(plus_x(field, nbr, valid))
        skeleton = carbon.Skeleton(self.system)
        skeleton.sequence("plus_x", [k], occ=carbon.OCC.standard())
        skeleton.run()
        skeleton.delete()
        got = nbr.to_numpy()[0]
        x = np.broadcast_to(np.arange(NX, dtype=np.float32)[:, None, None], (NX, NY, NZ))
        np.testing.assert_array_equal(got[:-1], x[:-1] + 1.0)
        np.testing.assert_array_equal(got[-1], np.full((NY, NZ), -1.0, dtype=np.float32))
        ok = valid.to_numpy()[0]
        np.testing.assert_array_equal(ok[:-1], np.ones((NX - 1, NY, NZ), dtype=np.int32))
        np.testing.assert_array_equal(ok[-1], np.zeros((NY, NZ), dtype=np.int32))

    def test_neighbour_validity_on_z_ends(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        dense = self.keep(carbon.Dense(self.system, NX, NY, NZ, halo_radius=1))
        field = self.keep(dense.new_field(1, dtype=wp.float32))
        valid = self.keep(dense.new_field(1, dtype=wp.int32))
        field.fill_run(1.0)

        @carbon.kernel
        def z_validity(loader, f, ok_out):
            fh = loader.read_stencil(f)
            vh = loader.write(ok_out)

            @loader.compute
            def body(idx: Any):
                up = bool(False)
                down = bool(False)
                fh.read_ngh(idx, carbon.ops.ngh_idx(wp.int8(0), wp.int8(0), wp.int8(1)), 0, wp.float32(0.0), up)
                fh.read_ngh(idx, carbon.ops.ngh_idx(wp.int8(0), wp.int8(0), wp.int8(-1)), 0, wp.float32(0.0), down)
                vh.write(idx, 0, wp.where(up, 1, 0) + wp.where(down, 2, 0))

        k = self.keep(z_validity(field, valid))
        skeleton = carbon.Skeleton(self.system)
        skeleton.sequence("z_validity", [k], occ=carbon.OCC.standard())
        skeleton.run()
        skeleton.delete()
        ok = valid.to_numpy()[0]
        np.testing.assert_array_equal(ok[:, :, 1:-1], np.full((NX, NY, NZ - 2), 3, dtype=np.int32))
        np.testing.assert_array_equal(ok[:, :, 0], np.full((NX, NY), 1, dtype=np.int32))
        np.testing.assert_array_equal(ok[:, :, -1], np.full((NX, NY), 2, dtype=np.int32))

    def test_odd_extent_3d_launch(self) -> None:
        # Extents that are not multiples of any block edge: every cell is visited exactly once
        # per view split, and padding threads of the 3D launch stay inactive.
        carbon, wp, np = self.carbon, self.wp, self.np
        nx, ny, nz = 70, 9, 13
        dense = self.keep(carbon.Dense(self.system, nx, ny, nz, halo_radius=1))
        field = self.keep(dense.new_field(1, dtype=wp.int32))
        stamp_out = self.keep(dense.new_field(1, dtype=wp.int32))

        @carbon.kernel
        def bump(loader, f):
            fh = loader.read_write(f)

            @loader.compute
            def body(idx: Any):
                fh.write(idx, 0, fh.read(idx, 0) + 1)

        @carbon.kernel
        def stamp(loader, f):
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                fh.write(idx, 0, carbon.ops.get_x(g) + 10 * carbon.ops.get_y(g) + 100 * carbon.ops.get_z(g))

        ones = np.ones((nx, ny, nz), dtype=np.int32)
        k = self.keep(bump(field))
        # GPUs split z into slabs; x and y are covered whole on every GPU.
        shapes = [k.launch_shape(gpu, 0) for gpu in range(self.n_gpus)]
        for grid, block in shapes:
            self.assertGreater(grid[1], 1)
            self.assertGreaterEqual(grid[0] * block[0], nx)
            self.assertGreaterEqual(grid[1] * block[1], ny)
        self.assertGreaterEqual(sum(grid[2] * block[2] for grid, block in shapes), nz)
        for views in ((0,), (1, 2)):
            with self.subTest(views=views):
                field.fill_run(0)
                for view in views:
                    k.run(data_view=view)
                np.testing.assert_array_equal(field.to_numpy()[0], ones)

        with stamp(stamp_out) as ks:
            ks.run()
        x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        np.testing.assert_array_equal(stamp_out.to_numpy()[0], (x + 10 * y + 100 * z).astype(np.int32))


if __name__ == "__main__":
    unittest.main()
