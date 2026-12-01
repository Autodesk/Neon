#!/usr/bin/env python3
"""carbon.kernel objects under carbon.Skeleton: OCC modes, halos, stream graph, data views."""

import unittest
from typing import Any

from _carbon_case import CarbonCase

NX, NY, NZ = 12, 10, 16


class CarbonKernelSkeleton(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @wp.func
        def encode(g: Any):
            return wp.float32(carbon.ops.get_x(g) + 7 * carbon.ops.get_y(g) + 31 * carbon.ops.get_z(g))

        @carbon.kernel
        def seed(loader, u, scale: float):
            uh = loader.write(u)

            @loader.compute
            def body(idx: Any):
                uh.write(idx, 0, scale * encode(uh.global_idx(idx)))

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

        @carbon.kernel
        def add_into(loader, a, b):
            ah = loader.read_write(a)
            bh = loader.read(b)

            @loader.compute
            def body(idx: Any):
                ah.write(idx, 0, ah.read(idx, 0) + bh.read(idx, 0))

        cls.encode = staticmethod(encode)
        cls.seed = staticmethod(seed)
        cls.jacobi = staticmethod(jacobi)
        cls.add_into = staticmethod(add_into)

    def setUp(self) -> None:
        super().setUp()
        carbon, wp = self.carbon, self.wp
        self.dense = self.keep(carbon.Dense(self.system, NX, NY, NZ, halo_radius=1))
        self.u = self.keep(self.dense.new_field(1, dtype=wp.float32))
        self.v = self.keep(self.dense.new_field(1, dtype=wp.float32))
        self.keep(self.seed(self.u, 1.0)).run()

    def _encoded(self, scale: float = 1.0):
        np = self.np
        x, y, z = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
        return (scale * (x + 7 * y + 31 * z)).astype(np.float32)

    def _jacobi_ref(self, u):
        np = self.np
        p = np.pad(u, 1)
        acc = p[:-2, 1:-1, 1:-1] + p[2:, 1:-1, 1:-1] + p[1:-1, :-2, 1:-1]
        acc = acc + p[1:-1, 2:, 1:-1] + p[1:-1, 1:-1, :-2] + p[1:-1, 1:-1, 2:]
        return (acc / np.float32(6.0)).astype(np.float32)

    def _skeleton(self, name, kernels, occ=None):
        skeleton = self.keep(self.carbon.Skeleton(self.system))
        skeleton.sequence(name, kernels, occ=occ)
        return skeleton

    def test_jacobi_all_occ_modes(self) -> None:
        OCC = self.carbon.OCC
        k = self.keep(self.jacobi(self.u, self.v))
        ref = self._jacobi_ref(self._encoded())
        for occ in (OCC.none(), OCC.standard(), OCC.extended(), OCC.twoWayExtended()):
            with self.subTest(occ=occ.to_string()):
                self.v.fill_run(-1.0)
                skeleton = self._skeleton("jacobi", [k], occ)
                self.assertEqual(skeleton.inserted_halo_count(), 1)
                skeleton.run()
                self.assertLess(float(abs(self.v.to_numpy()[0] - ref).max()), 1e-4)

    def test_ping_pong_iterations(self) -> None:
        a = self.keep(self.jacobi(self.u, self.v))
        b = self.keep(self.jacobi(self.v, self.u))
        skeleton = self._skeleton("ping_pong", [a, b], self.carbon.OCC.standard())
        self.assertEqual(skeleton.inserted_halo_count(), 2)
        ref = self._encoded()
        for _ in range(3):
            skeleton.run()
            ref = self._jacobi_ref(self._jacobi_ref(ref))
        self.assertLess(float(abs(self.u.to_numpy()[0] - ref).max()), 1e-3)

    def test_direct_run_after_field_halo_update(self) -> None:
        k = self.keep(self.jacobi(self.u, self.v))
        self.u.halo_update_run()
        k.run()
        self.assertLess(float(abs(self.v.to_numpy()[0] - self._jacobi_ref(self._encoded())).max()), 1e-4)

    def test_independent_kernels_get_their_own_streams(self) -> None:
        fill_u = self.keep(self.seed(self.u, 1.0))
        fill_v = self.keep(self.seed(self.v, 2.0))
        combine = self.keep(self.add_into(self.u, self.v))
        skeleton = self._skeleton("graph", [fill_u, fill_v, combine])
        self.assertEqual(skeleton.kernel_streams(), [0, 1, 0])
        skeleton.run()
        self.assertEqual(float(abs(self.u.to_numpy()[0] - self._encoded(3.0)).max()), 0.0)

    def test_internal_and_boundary_views_cover_standard(self) -> None:
        k = self.keep(self.seed(self.v, 5.0))
        self.v.fill_run(0.0)
        k.run(data_view=1)
        internal = self.v.to_numpy()[0]
        k.run(data_view=2)
        both = self.v.to_numpy()[0]
        self.assertEqual(float(abs(both - self._encoded(5.0)).max()), 0.0)
        if self.n_gpus > 1:
            self.assertGreater(int((internal == 0.0).sum()), 0)

    def test_dtypes_and_closures(self) -> None:
        np, wp, carbon = self.np, self.wp, self.carbon
        d = self.keep(self.dense.new_field(2, dtype=wp.float64))
        i = self.keep(self.dense.new_field(1, dtype=wp.int32))
        m = self.keep(self.dense.new_field(1, dtype=wp.uint8))
        offset = wp.vec2d(0.5, -0.25)

        @carbon.kernel
        def mixed(loader, d, i, m, threshold: int):
            dh = loader.write(d)
            ih = loader.write(i)
            mh = loader.write(m)

            @loader.compute
            def body(idx: Any):
                g = dh.global_idx(idx)
                x = carbon.ops.get_x(g)
                dh.write(idx, 0, wp.float64(x) + offset[0])
                dh.write(idx, 1, wp.float64(x) + offset[1])
                ih.write(idx, 0, wp.int32(x * 3))
                mh.write(idx, 0, wp.where(x < threshold, wp.uint8(1), wp.uint8(0)))

        with mixed(d, i, m, 4) as k:
            k.run()
        x = np.broadcast_to(np.arange(NX)[:, None, None], (NX, NY, NZ))
        self.assertEqual(float(abs(d.to_numpy()[0] - (x + 0.5)).max()), 0.0)
        self.assertEqual(float(abs(d.to_numpy()[1] - (x - 0.25)).max()), 0.0)
        self.assertTrue(bool((i.to_numpy()[0] == 3 * x).all()))
        self.assertTrue(bool((m.to_numpy()[0] == (x < 4)).all()))


if __name__ == "__main__":
    unittest.main()
