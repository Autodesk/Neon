#!/usr/bin/env python3
"""Per-GPU category breakdown of a cg_poisson nsys capture (``nsys export -t sqlite``).

For the timed window (iteration NVTX ranges after the first quarter) reports, per GPU
and averaged per range:

* compute kernels (s:=Ap, x+=ap, p:=r+..., set_*),
* reduce stage-1 / fused map-reduce kernels,
* cub::DeviceReduce::Reduce,
* publish_combine / peer-scalar kernels,
* halo memcpy,
* other GPU work,
* idle (gaps in the merged busy intervals).

Compare a 1-GPU capture to an 8-GPU one: the 8-GPU per-category time minus
(1-GPU category time)/8 isolates the multi-GPU tax.

Usage::

    nsys_gpu_breakdown.py capture.sqlite [--range cg_iter_pair]
"""

from __future__ import annotations

import argparse
import collections
import re
import sqlite3
import sys
from pathlib import Path


def _validated_sqlite(raw: str) -> Path:
    path = Path(raw).expanduser().resolve()
    if path.suffix != ".sqlite" or not path.is_file():
        raise argparse.ArgumentTypeError(f"expected an existing .sqlite file, got {raw!r}")
    return path


def _merge_busy(intervals):
    busy = 0
    gaps = []
    cur = None
    for s, e in sorted(intervals):
        if cur is None:
            cur = [s, e]
        elif s <= cur[1]:
            cur[1] = max(cur[1], e)
        else:
            busy += cur[1] - cur[0]
            gaps.append(s - cur[1])
            cur = [s, e]
    if cur is not None:
        busy += cur[1] - cur[0]
    return busy, gaps


def _category(name: str) -> str:
    """Map CUPTI shortName (not NVTX labels) onto a coarse bucket."""
    n = name.lower()
    if "publish_combine" in n or "merge_pair" in n:
        return "publish_combine"
    if "devicereduce" in n or n.startswith("cub"):
        return "cub_reduce"
    if "memcpy" in n:
        return "halo_memcpy"
    if "memset" in n:
        return "other"
    # Carbon's typed launches: dense_grid_kernel (compute) vs dense_grid_reduce_kernel_*.
    if "reduce_kernel" in n or "block_reduce" in n:
        return "reduce_stage1"
    if "grid_kernel" in n or "compute" in n:
        return "compute"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("sqlite", type=_validated_sqlite)
    ap.add_argument("--range", default="cg_iter_pair",
                    help="NVTX range marking one timed loop iteration")
    args = ap.parse_args()

    con = sqlite3.connect(f"file:{args.sqlite.as_posix()}?mode=ro", uri=True)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    nvtx = con.execute(
        "SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)) "
        "FROM NVTX_EVENTS WHERE end IS NOT NULL").fetchall()
    iters = sorted((s, e) for s, e, t in nvtx if t == args.range)
    if len(iters) < 4:
        print(f"need at least 4 '{args.range}' NVTX ranges, found {len(iters)}", file=sys.stderr)
        return 1
    iters = iters[len(iters) // 4 :]
    w0, w1 = iters[0][0], iters[-1][1]
    n_it = len(iters)
    host_med = sorted(e - s for s, e in iters)[n_it // 2] / 1e3

    tables = {r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    rows = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        for st, en, did, nid in con.execute(
                "SELECT start, end, deviceId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL "
                "WHERE start BETWEEN ? AND ?", (w0, w1)):
            rows.append((st, en, did, _category(names.get(nid, str(nid)))))
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for st, en, did in con.execute(
                "SELECT start, end, deviceId FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                "WHERE start BETWEEN ? AND ?", (w0, w1)):
            rows.append((st, en, did, "halo_memcpy"))
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        for st, en, did in con.execute(
                "SELECT start, end, deviceId FROM CUPTI_ACTIVITY_KIND_MEMSET "
                "WHERE start BETWEEN ? AND ?", (w0, w1)):
            rows.append((st, en, did, "other"))

    if not rows:
        print("no GPU activity in the timed window", file=sys.stderr)
        return 1

    devices = sorted({r[2] for r in rows})
    cats = ("compute", "reduce_stage1", "cub_reduce", "publish_combine", "halo_memcpy", "other")
    print(f"{args.sqlite.name}: {n_it} '{args.range}' ranges, median {host_med:.1f} us, "
          f"{len(devices)} GPU(s)")
    print(f"  {'dev':>4}  {'busy%':>6}  {'idle_us':>8}  " +
          "  ".join(f"{c:>14}" for c in cats))

    totals = collections.Counter()
    for dev in devices:
        mine = [(s, e, c) for s, e, d, c in rows if d == dev]
        busy, gaps = _merge_busy((s, e) for s, e, _ in mine)
        span = max(e for _, e, _ in mine) - min(s for s, _, _ in mine)
        by_cat = collections.Counter()
        for s, e, c in mine:
            by_cat[c] += e - s
        idle = sum(gaps)
        print(f"  {dev:4d}  {busy / span * 100:5.1f}%  {idle / n_it / 1e3:8.1f}  " +
              "  ".join(f"{by_cat[c] / n_it / 1e3:14.1f}" for c in cats))
        for c in cats:
            totals[c] += by_cat[c]
        totals["idle"] += idle

    n_dev = len(devices)
    print(f"  {'avg':>4}  {'':6}  {totals['idle'] / n_dev / n_it / 1e3:8.1f}  " +
          "  ".join(f"{totals[c] / n_dev / n_it / 1e3:14.1f}" for c in cats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
