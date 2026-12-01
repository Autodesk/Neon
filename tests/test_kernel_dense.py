#!/usr/bin/env python3
"""carbon kernels over Dense grids: dtypes, components, neighbour validity."""

import unittest
from typing import Any

from _carbon_case import CarbonCase

NX, NY, NZ = 8, 6, 10


class CarbonKernelDense(CarbonCase):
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
        # Dense's packed-offset read_ngh currently stubs is_valid=true; boundary
        # behaviour is observed through the alternative value. Real validity out-params
        # are covered on Block (test_kernel_block.test_offset_read_ngh_validity).
        carbon, wp, np = self.carbon, self.wp, self.np
        dense = self.keep(carbon.Dense(self.system, NX, NY, NZ, halo_radius=1))
        field = self.keep(dense.new_field(1, dtype=wp.float32))
        nbr = self.keep(dense.new_field(1, dtype=wp.float32))

        @carbon.kernel
        def seed(loader, f):
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                g = fh.global_idx(idx)
                fh.write(idx, 0, wp.float32(carbon.ops.get_x(g)))

        @carbon.kernel
        def plus_x(loader, f, out):
            fh = loader.read_stencil(f)
            oh = loader.write(out)

            @loader.compute
            def body(idx: Any):
                # Offset form (ox,oy,oz) and packed ngh_idx form must agree.
                a = fh.read_ngh(idx, 1, 0, 0, 0, wp.float32(-1.0))
                ngh = carbon.ops.ngh_idx(wp.int8(1), wp.int8(0), wp.int8(0))
                ok = bool(False)
                b = fh.read_ngh(idx, ngh, 0, wp.float32(-1.0), ok)
                oh.write(idx, 0, wp.where(a == b, a, wp.float32(-99.0)))

        with seed(field) as k:
            k.run()
        k = self.keep(plus_x(field, nbr))
        skeleton = carbon.Skeleton(self.system)
        skeleton.sequence("plus_x", [k], occ=carbon.OCC.standard())
        skeleton.run()
        skeleton.delete()
        got = nbr.to_numpy()[0]
        x = np.broadcast_to(np.arange(NX, dtype=np.float32)[:, None, None], (NX, NY, NZ))
        np.testing.assert_array_equal(got[:-1], x[:-1] + 1.0)
        np.testing.assert_array_equal(got[-1], np.full((NY, NZ), -1.0, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
