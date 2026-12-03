#!/usr/bin/env python3
"""carbon kernels over Block grids."""

import unittest
from typing import Any

from _carbon_case import CarbonCase

BX, BY, BZ = 24, 16, 40


class CarbonKernelBlock(CarbonCase):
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
                v = wp.float32(carbon.ops.get_x(g) + 32 * carbon.ops.get_y(g) + 1024 * carbon.ops.get_z(g))
                uh.write(idx, 0, v)
                uh.write(idx, 1, -v)

        @carbon.kernel
        def laplace(loader, u, v):
            uh = loader.read_stencil(u)
            vh = loader.write(v)

            @loader.compute
            def body(idx: Any):
                for c in range(2):
                    s = wp.float32(-6.0) * uh.read(idx, c)
                    s += uh.read_ngh(idx, 1, 0, 0, c, wp.float32(0.0))
                    s += uh.read_ngh(idx, -1, 0, 0, c, wp.float32(0.0))
                    s += uh.read_ngh(idx, 0, 1, 0, c, wp.float32(0.0))
                    s += uh.read_ngh(idx, 0, -1, 0, c, wp.float32(0.0))
                    s += uh.read_ngh(idx, 0, 0, 1, c, wp.float32(0.0))
                    s += uh.read_ngh(idx, 0, 0, -1, c, wp.float32(0.0))
                    vh.write(idx, c, s)

        @carbon.kernel
        def valid_neighbours(loader, u, n):
            uh = loader.read_stencil(u)
            nh = loader.write(n)

            @loader.compute
            def body(idx: Any):
                count = int(0)
                for d in range(6):
                    sign = wp.int8(1 - 2 * (d % 2))
                    axis = d // 2
                    ngh = carbon.ops.ngh_idx(
                        wp.where(axis == 0, sign, wp.int8(0)),
                        wp.where(axis == 1, sign, wp.int8(0)),
                        wp.where(axis == 2, sign, wp.int8(0)),
                    )
                    ok = bool(False)
                    uh.read_ngh(idx, ngh, 0, wp.float32(0.0), ok)
                    if ok:
                        count += 1
                nh.write(idx, 0, wp.float32(count) + wp.where(uh.is_valid(idx), 0.0, 100.0))

        cls.seed = staticmethod(seed)
        cls.laplace = staticmethod(laplace)
        cls.valid_neighbours = staticmethod(valid_neighbours)

    def setUp(self) -> None:
        super().setUp()
        wp, carbon = self.wp, self.carbon
        self.block = self.keep(carbon.Block(self.system, BX, BY, BZ))
        self.u = self.keep(self.block.new_field(2, dtype=wp.float32))
        self.v = self.keep(self.block.new_field(2, dtype=wp.float32))
        with self.seed(self.u) as k:
            k.run()

    def _u_reference(self):
        np = self.np
        x, y, z = np.meshgrid(np.arange(BX), np.arange(BY), np.arange(BZ), indexing="ij")
        u = (x + 32 * y + 1024 * z).astype(np.float32)
        return np.stack([u, -u])

    def test_seed(self) -> None:
        self.assertEqual(float(abs(self.u.to_numpy() - self._u_reference()).max()), 0.0)

    def test_laplace_skeleton(self) -> None:
        np, carbon = self.np, self.carbon
        u = np.pad(self._u_reference(), ((0, 0), (1, 1), (1, 1), (1, 1)))
        c = u[:, 1:-1, 1:-1, 1:-1]
        ref = -6.0 * c
        for axis in (1, 2, 3):
            ref += np.roll(u, 1, axis)[:, 1:-1, 1:-1, 1:-1] + np.roll(u, -1, axis)[:, 1:-1, 1:-1, 1:-1]
        k = self.keep(self.laplace(self.u, self.v))
        for occ in (carbon.OCC.none(), carbon.OCC.standard()):
            with self.subTest(occ=occ):
                skeleton = carbon.Skeleton(self.system)
                skeleton.sequence("laplace", [k], occ=occ)
                skeleton.run()
                if self.n_gpus > 1:
                    self.assertEqual(skeleton.inserted_halo_count(), 1)
                skeleton.delete()
                self.assertEqual(float(abs(self.v.to_numpy() - ref).max()), 0.0)

    def test_offset_read_ngh_validity(self) -> None:
        np, carbon = self.np, self.carbon
        n = self.keep(self.block.new_field(1, dtype=self.wp.float32))
        k = self.keep(self.valid_neighbours(self.u, n))
        skeleton = carbon.Skeleton(self.system)
        skeleton.sequence("valid", [k])
        skeleton.run()
        skeleton.delete()
        ref = np.full((BX, BY, BZ), 6.0, dtype=np.float32)
        for axis, extent in enumerate((BX, BY, BZ)):
            for end in (0, extent - 1):
                sl = [slice(None)] * 3
                sl[axis] = end
                ref[tuple(sl)] -= 1.0
        self.assertEqual(float(abs(n.to_numpy()[0] - ref).max()), 0.0)

    def test_dtype_roundtrip(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        cases = (
            (wp.float32, np.float32, 1),
            (wp.float64, np.float64, 1),
            (wp.int32, np.int32, 1),
            (wp.int64, np.int64, 1),
            (wp.uint8, np.uint8, 1),
            (wp.float32, np.float32, 3),
            (wp.uint8, np.uint8, 3),
        )
        x, y, z = np.meshgrid(np.arange(BX), np.arange(BY), np.arange(BZ), indexing="ij")
        base = x + 10 * y + 100 * z
        for dtype, np_dtype, ncomp in cases:
            with self.subTest(dtype=dtype, ncomp=ncomp):
                field = self.keep(self.block.new_field(ncomp, dtype=dtype))

                @carbon.kernel
                def stamp(loader, f, components: int):
                    fh = loader.write(f)

                    @loader.compute
                    def body(idx: Any):
                        g = fh.global_idx(idx)
                        b = carbon.ops.get_x(g) + 10 * carbon.ops.get_y(g) + 100 * carbon.ops.get_z(g)
                        for c in range(components):
                            fh.write(idx, c, dtype(b + c))

                with stamp(field, ncomp) as k:
                    k.run()
                got = field.to_numpy()
                for c in range(ncomp):
                    np.testing.assert_array_equal(got[c], (base + c).astype(np_dtype))

    def test_internal_and_boundary_views_cover_standard(self) -> None:
        carbon, wp, np = self.carbon, self.wp, self.np
        out = self.keep(self.block.new_field(1, dtype=wp.float32))

        @carbon.kernel
        def stamp(loader, f, value: float):
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                fh.write(idx, 0, value + wp.float32(carbon.ops.get_x(g) + 32 * carbon.ops.get_y(g) + 1024 * carbon.ops.get_z(g)))

        # Baseline without the offset, so cells a view skipped are detectable.
        with stamp(out, 0.0) as baseline:
            baseline.run()
        with stamp(out, 5.0) as k:
            k.run(data_view=1)
            internal = out.to_numpy()[0]
            k.run(data_view=2)
            both = out.to_numpy()[0]
        expected = self._u_reference()[0] + np.float32(5.0)
        np.testing.assert_array_equal(both, expected)
        if self.n_gpus > 1:
            self.assertGreater(int((internal != expected).sum()), 0)

    def test_generated_module(self) -> None:
        k = self.keep(self.laplace(self.u, self.v))
        source = k.source_path.read_text()
        self.assertIn("def entry(_carbon_span: _T_span, uh: _T_uh, vh: _T_vh):", source)
        self.assertIs(k.generated.values["_T_span"], self.carbon.warp_types.CarbonBlockSpan)


if __name__ == "__main__":
    unittest.main()
