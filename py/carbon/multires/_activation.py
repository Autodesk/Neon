"""Neon mGrid activation rules applied to per-level sparsity masks.

Neon's ``mGrid`` does not use the user's per-level masks verbatim; it derives the active set
from them in four passes (``libNeonDomain/.../mGrid/mGrid.cpp``, phases 2-4):

1. Block filling: a ``R^3`` user block whose mask hits any voxel is activated whole.
2. Parent activation: every such block activates its parent voxel one level coarser (these
   become the ``has_child`` cells that receive coalescence/accumulation from the finer level).
3. Overlap culling (optional, Neon default on): a refined voxel whose in-domain 26 neighbours
   are all refined is removed.
4. Strong balancing (optional, Neon default on): an active voxel's 26 neighbours must exist at
   the same or the next coarser level; otherwise the intermediate level is activated, until
   convergence.

Masks produced for Neon (e.g. XLB's mesher, which marks coarse levels only where no finer level
exists) rely on these rules, so the sparse ``Mgrid`` constructor applies them before handing
dense per-level masks to the C ABI.
"""

from __future__ import annotations

import numpy as np


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _place(mask, origin, extent):
    """Dense bool array of ``extent`` holding ``mask`` (non-zero == active) at ``origin``."""
    out = np.zeros(extent, dtype=bool)
    m = np.asarray(mask) != 0
    src = []
    dst = []
    for axis in range(3):
        lo = max(origin[axis], 0)
        hi = min(origin[axis] + m.shape[axis], extent[axis])
        if hi <= lo:
            return out
        dst.append(slice(lo, hi))
        src.append(slice(lo - origin[axis], hi - origin[axis]))
    out[tuple(dst)] = m[tuple(src)]
    return out


def _block_any(a, r: int):
    """OR-reduce ``a`` over ``r^3`` blocks; the result has the ceil-divided shape."""
    shape = tuple(_ceil_div(s, r) * r for s in a.shape)
    padded = np.zeros(shape, dtype=bool)
    padded[: a.shape[0], : a.shape[1], : a.shape[2]] = a
    bx, by, bz = (s // r for s in shape)
    return padded.reshape(bx, r, by, r, bz, r).any(axis=(1, 3, 5))


def _upsample(a, r: int, extent):
    """Repeat each voxel of ``a`` into an ``r^3`` block, cropped to ``extent``."""
    up = a.repeat(r, axis=0).repeat(r, axis=1).repeat(r, axis=2)
    return up[: extent[0], : extent[1], : extent[2]]


def _neighbourhood(a, pad_value: bool, reduce):
    """Reduce ``a`` over each voxel's 3^3 neighbourhood; out-of-domain reads ``pad_value``."""
    p = np.pad(a, 1, constant_values=pad_value)
    nx, ny, nz = a.shape
    out = p[1 : nx + 1, 1 : ny + 1, 1 : nz + 1].copy()
    for k in range(3):
        for j in range(3):
            for i in range(3):
                if i == 1 and j == 1 and k == 1:
                    continue
                out = reduce(out, p[i : i + nx, j : j + ny, k : k + nz])
    return out


def neon_activation(
    masks,
    origins,
    finest,
    ref_factor: int,
    *,
    cull_overlaps: bool = True,
    strong_balance: bool = True,
):
    """Return one dense bool array per level (level extent, origin ``(0, 0, 0)``)."""
    r = ref_factor
    depth = len(masks)
    extents = [
        tuple(_ceil_div(finest[a], r**lvl) for a in range(3)) for lvl in range(depth)
    ]
    active = [np.zeros(extents[lvl], dtype=bool) for lvl in range(depth)]

    for lvl in range(depth):
        user_blocks = _block_any(_place(masks[lvl], origins[lvl], extents[lvl]), r)
        active[lvl] |= _upsample(user_blocks, r, extents[lvl])
        if lvl + 1 < depth:
            ext = extents[lvl + 1]
            active[lvl + 1] |= user_blocks[: ext[0], : ext[1], : ext[2]]

    if cull_overlaps:
        for lvl in range(depth - 1, 0, -1):
            ext = extents[lvl]
            refined = _block_any(active[lvl - 1], r)[: ext[0], : ext[1], : ext[2]]
            all_refined = _neighbourhood(refined, True, np.logical_and)
            active[lvl] &= ~all_refined

    if strong_balance:
        again = True
        while again:
            again = False
            for lvl in range(depth):
                ext = extents[lvl]
                pending = _neighbourhood(active[lvl], False, np.logical_or) & ~active[lvl]
                if lvl + 1 < depth:
                    pending &= ~_upsample(active[lvl + 1], r, ext)
                for coarser in range(lvl + 2, depth):
                    if not pending.any():
                        break
                    hit = pending & _upsample(active[coarser], r**(coarser - lvl), ext)
                    if hit.any():
                        coords = np.argwhere(hit) // r ** (coarser - 1 - lvl)
                        target = active[coarser - 1]
                        fresh = ~target[coords[:, 0], coords[:, 1], coords[:, 2]]
                        if fresh.any():
                            target[coords[:, 0], coords[:, 1], coords[:, 2]] = True
                            again = True
                        pending &= ~hit

    return active
