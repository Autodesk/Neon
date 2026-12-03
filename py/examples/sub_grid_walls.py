#!/usr/bin/env python3
"""carbon.SubGrid with carbon.kernel: work on the walls of a box only.

1. A Dense kernel labels the six faces of the box (label 1) in a uint8 field.
2. ``grid.new_sub_grid(labels, mask=(1,))`` packs the labelled cells into a SubGrid.
3. Two kernels run over the SubGrid only, one thread per wall cell:
   - ``wall_flux`` stencil-reads the parent field ``u`` (own cell and the cell above it,
     which may live on the other GPU) into the compact SubGrid field ``q``;
   - ``wall_bc`` writes ``2 * q`` back into ``u`` at the wall cells.
4. A Skeleton runs both with OCC: it inserts the halo update for ``u`` and splits
   ``wall_flux`` into internal and boundary lanes.

Run from the carbon repo root:  python py/examples/sub_grid_walls.py
"""

from __future__ import annotations

from typing import Any

from _carbon_env import require_warp, setup_paths

setup_paths()
wp = require_warp()

import numpy as np  # noqa: E402

import carbon  # noqa: E402

NX, NY, NZ = 48, 40, 32
WALL = 1


@carbon.kernel
def seed(loader: carbon.Loader, u, labels):
    uh = loader.write(u)
    lh = loader.write(labels)

    @loader.compute
    def body(idx: Any):
        g = uh.global_idx(idx)
        x = carbon.ops.get_x(g)
        y = carbon.ops.get_y(g)
        z = carbon.ops.get_z(g)
        uh.write(idx, 0, wp.float32(x + 64 * y + 4096 * z))
        on_face = x == 0 or y == 0 or z == 0 or x == NX - 1 or y == NY - 1 or z == NZ - 1
        lh.write(idx, 0, wp.where(on_face, wp.uint8(WALL), wp.uint8(0)))


@carbon.kernel
def wall_flux(loader: carbon.Loader, walls, u, q):
    loader.set_grid(walls)
    uh = loader.read_stencil(u)  # parent field, read through its halo
    qh = loader.write(q)  # SubGrid field, one value per wall cell

    @loader.compute
    def body(idx: Any):
        above = uh.read_ngh(idx, 0, 0, 1, 0, wp.float32(-1.0))
        qh.write(idx, 0, uh.read(idx, 0) + above)


@carbon.kernel
def wall_bc(loader: carbon.Loader, walls, u, q):
    loader.set_grid(walls)
    uh = loader.write(u)
    qh = loader.read(q)

    @loader.compute
    def body(idx: Any):
        uh.write(idx, 0, 2.0 * qh.read(idx, 0))


def reference(u0: np.ndarray, locations: np.ndarray):
    x, y, z = locations.T
    above = np.where(z + 1 < NZ, u0[np.minimum(x, NX - 1), y, np.minimum(z + 1, NZ - 1)], -1.0)
    q = u0[x, y, z] + above
    u = u0.copy()
    u[x, y, z] = 2.0 * q
    return q, u


def main() -> None:
    gate = carbon.init(enable_warp=True)
    system = carbon.System(gate)
    grid = carbon.Dense(system, NX, NY, NZ, halo_radius=1)
    u = grid.new_field(1, dtype=wp.float32)
    labels = grid.new_field(1, dtype=wp.uint8)

    with seed(u, labels) as k:
        k.run()
    u0 = u.to_numpy()[0]

    walls = grid.new_sub_grid(labels, mask=(WALL,), name="walls")
    q = walls.new_field(1, dtype=wp.float32)
    print(f"walls: {walls.total_count} of {NX * NY * NZ} cells,",
          ", ".join(f"gpu {g}: {walls.count(g)}" for g in range(walls.gpu_count)))

    flux = wall_flux(walls, u, q)
    bc = wall_bc(walls, u, q)
    print("generated:", flux.source_path)

    skeleton = carbon.Skeleton(system)
    skeleton.sequence("walls", [flux, bc], occ=carbon.OCC.standard())
    skeleton.run()
    print("halo updates inserted:", skeleton.inserted_halo_count())

    q_ref, u_ref = reference(u0, walls.global_locations())
    q_err = float(abs(q.to_numpy()[0] - q_ref).max())
    u_err = float(abs(u.to_numpy()[0] - u_ref).max())
    print(f"max |q - ref| = {q_err}, max |u - ref| = {u_err}")
    assert q_err == 0.0 and u_err == 0.0

    skeleton.delete()
    for obj in (flux, bc, q, walls, labels, u, grid, system):
        obj.delete()


if __name__ == "__main__":
    main()
