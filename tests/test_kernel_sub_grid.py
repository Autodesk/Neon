#!/usr/bin/env python3
"""carbon kernels over a carbon::SubGrid<Dense>."""

import unittest
from typing import Any

from _carbon_case import CarbonCase

NX, NY, NZ = 24, 20, 16
WALL = 1
INSIDE = 2


class CarbonKernelSubGrid(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @carbon.kernel
        def seed(loader, u, labels):
            uh = loader.write(u)
            lh = loader.write(labels)

            @loader.compute
            def body(idx: Any):
                g = uh.global_idx(idx)
                x = carbon.ops.get_x(g)
                y = carbon.ops.get_y(g)
                z = carbon.ops.get_z(g)
                uh.write(idx, 0, wp.float32(x + 32 * y + 1024 * z))
                on_face = x == 0 or y == 0 or z == 0 or x == NX - 1 or y == NY - 1 or z == NZ - 1
                lh.write(idx, 0, wp.where(on_face, wp.uint8(WALL), wp.uint8(INSIDE)))

        @carbon.kernel
        def flux(loader, walls, u, q):
            loader.set_grid(walls)
            uh = loader.read_stencil(u)
            qh = loader.write(q)

            @loader.compute
            def body(idx: Any):
                qh.write(idx, 0, uh.read(idx, 0) + uh.read_ngh(idx, 0, 0, 1, 0, wp.float32(-1.0)))

        @carbon.kernel
        def scale(loader, sub, u, q, factor: float):
            loader.set_grid(sub)
            uh = loader.write(u)
            qh = loader.read(q)

            @loader.compute
            def body(idx: Any):
                uh.write(idx, 0, factor * qh.read(idx, 0))

        cls.seed = staticmethod(seed)
        cls.flux = staticmethod(flux)
        cls.scale = staticmethod(scale)

    def setUp(self) -> None:
        super().setUp()
        wp, carbon = self.wp, self.carbon
        self.grid = self.keep(carbon.Dense(self.system, NX, NY, NZ, halo_radius=1))
        self.u = self.keep(self.grid.new_field(1, dtype=wp.float32))
        self.labels = self.keep(self.grid.new_field(1, dtype=wp.uint8))
        with self.seed(self.u, self.labels) as k:
            k.run()
        self.u0 = self.u.to_numpy()[0]
        self.walls = self.keep(self.grid.new_sub_grid(self.labels, mask=(WALL,), name="walls"))
        self.q = self.keep(self.walls.new_field(1, dtype=wp.float32))

    def _reference(self):
        np = self.np
        x, y, z = self.walls.global_locations().T
        above = np.where(z + 1 < NZ, self.u0[x, y, np.minimum(z + 1, NZ - 1)], -1.0)
        q = self.u0[x, y, z] + above
        u = self.u0.copy()
        u[x, y, z] = 2.0 * q
        return q, u

    def test_selection(self) -> None:
        np = self.np
        locations = self.walls.global_locations()
        self.assertEqual(self.walls.total_count, NX * NY * NZ - (NX - 2) * (NY - 2) * (NZ - 2))
        self.assertEqual(len({tuple(p) for p in locations}), len(locations))
        x, y, z = locations.T
        on_face = (x == 0) | (y == 0) | (z == 0) | (x == NX - 1) | (y == NY - 1) | (z == NZ - 1)
        self.assertTrue(bool(np.all(on_face)))

    def test_lane_index(self) -> None:
        wp, carbon = self.wp, self.carbon

        @carbon.kernel
        def lanes(loader, q):
            qh = loader.write(q)

            @loader.compute
            def body(idx: Any):
                qh.write(idx, 0, wp.float32(idx.lane))

        with lanes(self.q) as k:
            k.run()
        values = self.q.to_numpy()[0]
        expected = self.np.concatenate(
            [self.np.arange(self.walls.count(g), dtype=self.np.float32) for g in range(self.walls.gpu_count)]
        )
        self.assertTrue(bool((values == expected).all()))

    def test_direct_run_with_halo(self) -> None:
        self.u.halo_update_run()
        flux = self.keep(self.flux(self.walls, self.u, self.q))
        bc = self.keep(self.scale(self.walls, self.u, self.q, 2.0))
        flux.run()
        bc.run()
        q_ref, u_ref = self._reference()
        self.assertEqual(float(abs(self.q.to_numpy()[0] - q_ref).max()), 0.0)
        self.assertEqual(float(abs(self.u.to_numpy()[0] - u_ref).max()), 0.0)

    def test_skeleton_occ(self) -> None:
        carbon = self.carbon
        for occ in (carbon.OCC.none(), carbon.OCC.standard()):
            with self.subTest(occ=occ):
                with self.seed(self.u, self.labels) as k:
                    k.run()
                flux = self.keep(self.flux(self.walls, self.u, self.q))
                bc = self.keep(self.scale(self.walls, self.u, self.q, 2.0))
                skeleton = carbon.Skeleton(self.system)
                skeleton.sequence("walls", [flux, bc], occ=occ)
                skeleton.run()
                self.assertEqual(skeleton.inserted_halo_count(), 1)
                skeleton.delete()
                q_ref, u_ref = self._reference()
                self.assertEqual(float(abs(self.q.to_numpy()[0] - q_ref).max()), 0.0)
                self.assertEqual(float(abs(self.u.to_numpy()[0] - u_ref).max()), 0.0)

    def test_disjoint_sub_grids_run_unordered(self) -> None:
        carbon = self.carbon
        inside = self.keep(self.grid.new_sub_grid(self.labels, mask=(INSIDE,), name="inside"))
        q_in = self.keep(inside.new_field(1, dtype=self.wp.float32))
        a = self.keep(self.scale(self.walls, self.u, self.q, 1.0))
        b = self.keep(self.scale(inside, self.u, q_in, 1.0))
        skeleton = carbon.Skeleton(self.system)
        skeleton.sequence("disjoint", [a, b])
        self.assertEqual(len(set(skeleton.kernel_streams())), 2)
        skeleton.delete()

    def test_one_compile_per_definition(self) -> None:
        stats = self.carbon.codegen.stats
        inside = self.keep(self.grid.new_sub_grid(self.labels, mask=(INSIDE,), name="inside"))
        q_in = self.keep(inside.new_field(1, dtype=self.wp.float32))
        self.keep(self.scale(self.walls, self.u, self.q, 3.0))
        compiles = stats["compiles"]
        self.keep(self.scale(inside, self.u, q_in, 3.0))
        self.assertEqual(stats["compiles"], compiles)

    def test_rules(self) -> None:
        carbon = self.carbon
        other = self.keep(self.grid.new_sub_grid(self.labels, mask=(INSIDE,), name="other"))

        @carbon.kernel
        def dense_reads_sub(loader, u, q):
            loader.set_grid(u.get_grid())
            loader.read(q)

            @loader.compute
            def body(idx: Any):
                pass

        @carbon.kernel
        def stencil_on_sub(loader, q):
            loader.read_stencil(q)

            @loader.compute
            def body(idx: Any):
                pass

        @carbon.kernel
        def foreign_sub_field(loader, sub, q):
            loader.set_grid(sub)
            loader.read(q)

            @loader.compute
            def body(idx: Any):
                pass

        with self.assertRaisesRegex(ValueError, "own SubGrid"):
            dense_reads_sub(self.u, self.q)
        with self.assertRaisesRegex(ValueError, "stencil"):
            stencil_on_sub(self.q)
        with self.assertRaisesRegex(ValueError, "own SubGrid"):
            foreign_sub_field(other, self.q)
        with self.assertRaises(TypeError):
            self.grid.new_sub_grid(self.u, mask=(WALL,))


if __name__ == "__main__":
    unittest.main()
