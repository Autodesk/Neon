#!/usr/bin/env python3
"""Exact neighbour values across GPU slab boundaries (Dense and Block).

On one GPU this checks the global z ends only; with two or more GPUs the planes next to
every slab boundary are read through the halo.
"""

import unittest
from typing import Any

from _carbon_case import CarbonCase

NX, NY, NZ = 8, 6, 24
BX, BY, BZ = 16, 16, 48


class CarbonKernelHalo(CarbonCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wp, carbon = cls.wp, cls.carbon

        @carbon.kernel
        def seed_z(loader, f):
            fh = loader.write(f)

            @loader.compute
            def body(idx: Any):
                fh.write(idx, 0, wp.float32(carbon.ops.get_z(fh.global_idx(idx))))

        @carbon.kernel
        def z_neighbours(loader, f, up, down):
            fh = loader.read_stencil(f)
            uh = loader.write(up)
            dh = loader.write(down)

            @loader.compute
            def body(idx: Any):
                uh.write(idx, 0, fh.read_ngh(idx, 0, 0, 1, 0, wp.float32(-1.0)))
                dh.write(idx, 0, fh.read_ngh(idx, 0, 0, -1, 0, wp.float32(-1.0)))

        cls.seed_z = staticmethod(seed_z)
        cls.z_neighbours = staticmethod(z_neighbours)

    def _expected(self, shape):
        np = self.np
        nz = shape[2]
        z = np.broadcast_to(np.arange(nz, dtype=np.float32)[None, None, :], shape)
        up = np.where(z < nz - 1, z + 1.0, -1.0).astype(np.float32)
        down = np.where(z > 0, z - 1.0, -1.0).astype(np.float32)
        return up, down

    def _check(self, grid, shape, *, direct: bool = False) -> None:
        np, wp, carbon = self.np, self.wp, self.carbon
        f = self.keep(grid.new_field(1, dtype=wp.float32))
        up = self.keep(grid.new_field(1, dtype=wp.float32))
        down = self.keep(grid.new_field(1, dtype=wp.float32))
        with self.seed_z(f) as k:
            k.run()
        k = self.keep(self.z_neighbours(f, up, down))
        if direct:
            f.halo_update_run()
            k.run()
        else:
            skeleton = carbon.Skeleton(self.system)
            skeleton.sequence("z_neighbours", [k], occ=carbon.OCC.standard())
            skeleton.run()
            skeleton.delete()
        exp_up, exp_down = self._expected(shape)
        for name, got, exp in (("up", up.to_numpy()[0], exp_up), ("down", down.to_numpy()[0], exp_down)):
            bad = np.argwhere(got != exp)
            self.assertEqual(
                len(bad), 0, f"{name}: {len(bad)} wrong cells on z planes {np.unique(bad[:, 2]).tolist()}"
            )

    def test_dense_skeleton(self) -> None:
        dense = self.keep(self.carbon.Dense(self.system, NX, NY, NZ, halo_radius=1))
        self._check(dense, (NX, NY, NZ))

    def test_dense_direct_halo_update(self) -> None:
        dense = self.keep(self.carbon.Dense(self.system, NX, NY, NZ, halo_radius=1))
        self._check(dense, (NX, NY, NZ), direct=True)

    def test_block_skeleton(self) -> None:
        block = self.keep(self.carbon.Block(self.system, BX, BY, BZ))
        self._check(block, (BX, BY, BZ))


if __name__ == "__main__":
    unittest.main()
