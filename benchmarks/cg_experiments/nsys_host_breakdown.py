#!/usr/bin/env python3
"""Host-issue breakdown of a cg_poisson nsys capture (exported with ``nsys export -t sqlite``).

For the timed window (the iteration NVTX ranges after the first quarter) it reports:

* per-GPU busy fraction and idle time per iteration range,
* GPU start minus launch-API return latency (small => GPUs are waiting on the host),
* CUDA runtime API time per range, split by thread (main vs OpenMP workers),
* main-thread and (aggregated) worker-thread API time grouped by the innermost
  enclosing NVTX range.

Usage::

    nsys_host_breakdown.py capture.sqlite [--range cg_iter_pair]
"""

from __future__ import annotations

import argparse
import collections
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("sqlite", type=_validated_sqlite)
    ap.add_argument("--range", default="cg_iter_pair",
                    help="NVTX range marking one timed loop iteration (default: cg_iter_pair; "
                         "use cg_iter for --scalars host)")
    args = ap.parse_args()

    con = sqlite3.connect(f"file:{args.sqlite.as_posix()}?mode=ro", uri=True)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    nvtx = con.execute(
        "SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)), "
        "globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL").fetchall()
    iters = sorted((s, e) for s, e, t, _ in nvtx if t == args.range)
    if len(iters) < 4:
        print(f"need at least 4 '{args.range}' NVTX ranges, found {len(iters)}", file=sys.stderr)
        return 1
    iters = iters[len(iters) // 4:]
    w0, w1 = iters[0][0], iters[-1][1]
    n_it = len(iters)

    runtime = con.execute(
        "SELECT correlationId, start, end, globalTid, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
        "WHERE start BETWEEN ? AND ?", (w0, w1)).fetchall()
    rt_by_corr = {r[0]: r for r in runtime}
    acts = []
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY",
                  "CUPTI_ACTIVITY_KIND_MEMSET"):
        acts += con.execute(f"SELECT start, end, deviceId, correlationId FROM {table}").fetchall()
    acts = [a for a in acts if a[3] in rt_by_corr]
    if not acts:
        print("no GPU activity launched inside the timed window", file=sys.stderr)
        return 1
    g0 = min(a[0] for a in acts)
    g1 = max(a[1] for a in acts)

    host_med = sorted(e - s for s, e in iters)[n_it // 2] / 1e3
    print(f"{args.sqlite.name}: {n_it} '{args.range}' ranges, median {host_med:.1f} us, "
          f"window {(w1 - w0) / 1e6:.2f} ms")
    for dev in sorted({a[2] for a in acts}):
        busy, gaps = _merge_busy((a[0], a[1]) for a in acts if a[2] == dev)
        print(f"  dev{dev}: busy {busy / (g1 - g0) * 100:5.1f}%  idle/range "
              f"{sum(gaps) / n_it / 1e3:7.1f} us  gaps/range {len(gaps) / n_it:5.1f}")
    lat = sorted((a[0] - rt_by_corr[a[3]][2]) / 1e3 for a in acts)
    print(f"  GPU start - API return (us): p10 {lat[len(lat) // 10]:.1f}  "
          f"median {lat[len(lat) // 2]:.1f}  p90 {lat[9 * len(lat) // 10]:.1f}")

    per_thread = collections.Counter()
    for _, s, e, tid, _ in runtime:
        per_thread[tid] += e - s
    main_tid = max(per_thread, key=per_thread.get)
    workers = sorted(round(v / n_it / 1e3) for t, v in per_thread.items() if t != main_tid)
    print(f"  API us/range: main {per_thread[main_tid] / n_it / 1e3:.0f}, workers {workers}")

    # NVTX ranges from every thread (graph-level workers push their own labels).
    ranges_by_tid: dict[int, list[tuple[int, int, str]]] = collections.defaultdict(list)
    for s, e, t, g in nvtx:
        if t != args.range and w0 <= s <= w1:
            ranges_by_tid[g].append((s, e, t))
    for tid in ranges_by_tid:
        ranges_by_tid[tid].sort()

    def enclosing(tid: int, ts: int) -> str:
        best = None
        for s, e, t in ranges_by_tid.get(tid, ()):
            if s > ts:
                break
            if ts <= e and (best is None or e - s < best[1] - best[0]):
                best = (s, e, t)
        return best[2] if best else "<outside ranges>"

    def report(label: str, tid_pred) -> None:
        agg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
        for _, s, e, tid, name_id in runtime:
            if not tid_pred(tid):
                continue
            api = names[name_id].split("_v")[0]
            slot = agg[enclosing(tid, s)][api]
            slot[0] += 1
            slot[1] += e - s
        print(f"  {label} API by NVTX range (per range):")
        for rng, apis in sorted(agg.items(), key=lambda kv: -sum(v[1] for v in kv[1].values())):
            total = sum(v[1] for v in apis.values()) / n_it / 1e3
            top = sorted(apis.items(), key=lambda kv: -kv[1][1])[:5]
            detail = ", ".join(
                f"{k} {v[0] / n_it:.0f}x/{v[1] / n_it / 1e3:.0f}us" for k, v in top)
            print(f"    {rng:28s} {total:7.1f} us  {detail}")

    report("main-thread", lambda tid: tid == main_tid)
    if any(t != main_tid for t in per_thread):
        report("worker-thread (sum)", lambda tid: tid != main_tid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
