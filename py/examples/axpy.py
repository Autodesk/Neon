#!/usr/bin/env python3
"""axpy (y = a * x + y) with carbon.kernel.

Kernels are factories: they declare field accesses on a loader, which returns
handles, and one compute function that uses those handles. Carbon generates a
parameterized Warp kernel from it (handles become kernel arguments), so one
compile serves every GPU, data view and grid size.

Run from the carbon repo root:  python py/examples/axpy.py
"""

from __future__ import annotations

from typing import Any

from _carbon_env import require_warp, setup_paths

setup_paths()
wp = require_warp()

import carbon  # noqa: E402

NC = 2  # components per cell


@carbon.kernel
def seed(loader: carbon.Loader, x, y):
    xh = loader.write(x)
    yh = loader.write(y)

    @loader.compute
    def body(idx: Any):
        g = xh.global_idx(idx)
        v = wp.float32(carbon.ops.get_x(g) + 2 * carbon.ops.get_y(g) + 3 * carbon.ops.get_z(g))
        for c in range(NC):
            xh.write(idx, c, v + wp.float32(c))
            yh.write(idx, c, wp.float32(1.0))


@carbon.kernel
def axpy(loader: carbon.Loader, x, y, a: float):
    xh = loader.read(x)
    yh = loader.read_write(y)

    @loader.compute
    def body(idx: Any):
        for c in range(NC):
            yh.write(idx, c, a * xh.read(idx, c) + yh.read(idx, c))


def main() -> None:
    gate = carbon.init(enable_warp=True)
    system = carbon.System(gate)
    grid = carbon.Dense(system, 32, 24, 16)
    x = grid.new_field(NC, dtype=wp.float32)
    y = grid.new_field(NC, dtype=wp.float32)

    seed(x, y).run()

    k = axpy(x, y, 2.0)
    print("generated:", k.source_path)
    k.run()  # direct launch on every GPU

    skeleton = carbon.Skeleton(system)
    skeleton.sequence("axpy", [k])
    skeleton.run()  # same kernel through the skeleton

    xs, ys = x.to_numpy(), y.to_numpy()
    expected = 1.0 + 2 * (2.0 * xs)
    err = float(abs(ys - expected).max())
    print(f"max |y - expected| = {err}")
    assert err < 1e-4

    skeleton.delete()
    k.delete()
    x.delete()
    y.delete()
    grid.delete()
    system.delete()


if __name__ == "__main__":
    main()
