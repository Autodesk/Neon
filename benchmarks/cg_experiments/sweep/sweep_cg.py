#!/usr/bin/env python3
"""YAML-driven sweep for carbon_benchmark_cg_poisson.

Expand named series × axes (nx, gpus, overlap, precision, backend), run or
count jobs, and rewrite {out_dir}/progression.log with a live progress bar.

See README.md in this directory for the config model and CLI.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "sweep_cg.py requires PyYAML (pip install pyyaml)"
    ) from exc

# Series/axis control keys stripped from knobs (CLI gets nx/overlap/precision separately).
_AXIS_LIST_KEYS = frozenset({"gpus", "overlap", "precision", "backend", "nx"})
_SWEEP_ONLY = frozenset({"name"}) | _AXIS_LIST_KEYS

# Bool Options flags on cg_poisson (true → --kebab-flag).
_BOOL_FLAGS = frozenset(
    {
        "hp_halo",
        "fused_dots",
        "cuda_graph",
        "block_atomic",
        "sync_check",
        "profile_steps",
        "dot",
        "dot_matrix",
    }
)

# Underscore keys that map to hyphenated CLI flags.
_HYPHEN_KEYS = {
    "halo_exchange": "--halo-exchange",
    "hp_halo": "--hp-halo",
    "fused_dots": "--fused-dots",
    "cuda_graph": "--cuda-graph",
    "block_atomic": "--block-atomic",
    "sync_check": "--sync-check",
    "profile_steps": "--profile-steps",
    "dot_matrix": "--dot-matrix",
    "report_every": "--report_every",
    "max_iter": "--max_iter",
    "tol_rel": "--tol_rel",
    "tol_abs": "--tol_abs",
    "bd_min": "--bd_min",
    "bd_max": "--bd_max",
}


@dataclass
class Job:
    series: str
    nx: int
    gpus: int
    overlap: str
    precision: str
    backend: str
    binary: str
    knobs: dict[str, Any] = field(default_factory=dict)

    @property
    def overlap_tag(self) -> str:
        return self.overlap.replace("-", "_")

    def report_name(self) -> str:
        return (
            f"cg-dense-occ-n{self.nx}-g{self.gpus}-"
            f"{self.overlap_tag}-{self.precision}-{self.backend}.json"
        )

    def label(self) -> str:
        return (
            f"cg-dense-occ-n{self.nx}-g{self.gpus}-"
            f"{self.overlap_tag}-{self.series}-{self.precision}-{self.backend}"
        )


def _as_list(value: Any, default: list[Any] | None = None) -> list[Any]:
    if value is None:
        return list(default or [])
    if isinstance(value, list):
        return list(value)
    return [value]


def _cli_flag(key: str) -> str:
    if key in _HYPHEN_KEYS:
        return _HYPHEN_KEYS[key]
    return f"--{key}"


def knobs_to_argv(knobs: dict[str, Any]) -> list[str]:
    """Map job knobs to cg_poisson argv. Always pass nx/ny/nz; skip name/axis lists."""
    argv: list[str] = []
    skip = frozenset({"name", "gpus", "overlap", "precision", "backend"})
    for key, value in knobs.items():
        if key in skip:
            continue
        if isinstance(value, list):
            continue
        if key in _BOOL_FLAGS:
            if value is True:
                argv.append(_cli_flag(key))
            continue
        if isinstance(value, bool):
            if value:
                argv.append(_cli_flag(key))
            continue
        if value is None:
            continue
        argv.extend([_cli_flag(key), str(value)])
    return argv


def expand_jobs(cfg: dict[str, Any], series_filter: set[str] | None) -> list[Job]:
    if cfg.get("benchmark", "cg_poisson") != "cg_poisson":
        raise SystemExit(
            f"unsupported benchmark {cfg.get('benchmark')!r} (v1: cg_poisson only)"
        )

    defaults = dict(cfg.get("defaults") or {})
    axes = dict(cfg.get("axes") or {})
    binaries = dict(cfg.get("binaries") or {})
    legacy_binary = cfg.get("binary")
    if legacy_binary and "cuda" not in binaries:
        binaries["cuda"] = legacy_binary

    series_list = cfg.get("series") or []
    if not series_list:
        raise SystemExit("config has no series entries")

    jobs: list[Job] = []
    for series in series_list:
        if not isinstance(series, dict) or "name" not in series:
            raise SystemExit(f"series entry missing name: {series!r}")
        name = str(series["name"])
        if series_filter is not None and name not in series_filter:
            continue

        merged = {**defaults, **{k: v for k, v in series.items() if k != "name"}}
        # Axis lists: series overrides axes; else axes; else defaults / fallbacks.
        nx_list = _as_list(
            series.get("nx", axes.get("nx", defaults.get("nx"))),
            default=[defaults.get("nx", 320)],
        )
        gpus_list = _as_list(series.get("gpus", axes.get("gpus")), default=[1])
        overlap_list = _as_list(
            series.get("overlap", axes.get("overlap")),
            default=["none"],
        )
        prec_list = _as_list(
            series.get("precision", axes.get("precision", defaults.get("precision"))),
            default=["fp64"],
        )
        backend_list = _as_list(
            series.get("backend", axes.get("backend")),
            default=["cuda"],
        )

        fused = bool(merged.get("fused_dots", False))
        # Strip axis / sweep-control keys from knobs passed to the binary.
        knobs = {
            k: v
            for k, v in merged.items()
            if k not in _SWEEP_ONLY and not isinstance(v, list)
        }
        # Per-job nx/ny/nz are set below; overlap/precision added in build_argv.

        for nx in nx_list:
            nx_i = int(nx)
            for g in gpus_list:
                g_i = int(g)
                for ov in overlap_list:
                    ov_s = str(ov)
                    if fused and ov_s == "two-way-extended":
                        continue
                    for prec in prec_list:
                        prec_s = str(prec)
                        for backend in backend_list:
                            be = str(backend)
                            binary = binaries.get(be)
                            if not binary:
                                binary = ""
                            job_knobs = dict(knobs)
                            job_knobs["nx"] = nx_i
                            job_knobs["ny"] = nx_i
                            job_knobs["nz"] = nx_i
                            jobs.append(
                                Job(
                                    series=name,
                                    nx=nx_i,
                                    gpus=g_i,
                                    overlap=ov_s,
                                    precision=prec_s,
                                    backend=be,
                                    binary=str(binary),
                                    knobs=job_knobs,
                                )
                            )
    return jobs


def build_argv(job: Job, report_path: Path) -> list[str]:
    argv = [job.binary]
    argv.extend(knobs_to_argv(job.knobs))
    argv.extend(["--overlap", job.overlap])
    argv.extend(["--precision", job.precision])
    argv.extend(["--label", job.label()])
    argv.extend(["--report", str(report_path)])
    return argv


def cvd_for(gpus: int) -> str:
    return ",".join(str(i) for i in range(gpus))


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:  # NaN
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def write_progression(
    path: Path,
    *,
    config_name: str,
    started: str,
    total: int,
    done: int,
    ok: int,
    fail: int,
    skipped: int,
    eta_s: float | None,
    last_line: str,
    bar_width: int = 40,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frac = (done / total) if total else 1.0
    filled = int(round(bar_width * frac))
    bar = "#" * filled + "-" * (bar_width - filled)
    pct = 100.0 * frac
    text = (
        f"# cg sweep progression  started={started}  config={config_name}\n"
        f"# total={total}  done={done}  ok={ok}  fail={fail}  skip={skipped}  "
        f"eta={_fmt_eta(eta_s)}\n"
        f"[{bar}]  {done}/{total}  ({pct:.1f}%)\n"
        f"last: {last_line}\n"
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


_RESULT_RE = re.compile(r"(MDOFS=[^\s]+|ERROR|numerical[^\n]*)")


def extract_result_line(stdout: str) -> str:
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if "MDOFS=" in ln or "ERROR" in ln or "numerical" in ln.lower():
            return ln.strip()
    return lines[-1].strip() if lines else ""


def run_jobs(
    jobs: list[Job],
    *,
    out_dir: Path,
    config_name: str,
    progression_log: Path,
    fail_fast: bool,
    dry_run: bool,
) -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = out_dir / "sweep_manifest.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = fail = skipped = 0
    durations: list[float] = []
    write_progression(
        progression_log,
        config_name=config_name,
        started=started,
        total=len(jobs),
        done=0,
        ok=0,
        fail=0,
        skipped=0,
        eta_s=None,
        last_line="(starting)",
    )

    with manifest.open("a", encoding="utf-8") as man:
        for idx, job in enumerate(jobs, start=1):
            series_dir = out_dir / job.series
            series_dir.mkdir(parents=True, exist_ok=True)
            report_path = series_dir / job.report_name()
            argv = build_argv(job, report_path)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = cvd_for(job.gpus)
            short = (
                f"{job.series} n{job.nx} g{job.gpus} {job.overlap} "
                f"{job.precision} {job.backend}"
            )

            if dry_run:
                print(
                    f"DRY CVD={env['CUDA_VISIBLE_DEVICES']} {' '.join(argv)}",
                    flush=True,
                )
                last = f"{short}  DRY"
                status = "dry"
            elif not job.binary or not Path(job.binary).is_file():
                print(
                    f"SKIP {short}: binary missing ({job.binary!r})",
                    file=sys.stderr,
                    flush=True,
                )
                skipped += 1
                last = f"{short}  SKIP missing-binary"
                status = "skip"
                man.write(
                    json.dumps(
                        {
                            "status": status,
                            "series": job.series,
                            "nx": job.nx,
                            "gpus": job.gpus,
                            "overlap": job.overlap,
                            "precision": job.precision,
                            "backend": job.backend,
                            "binary": job.binary,
                            "report": str(report_path),
                        }
                    )
                    + "\n"
                )
                man.flush()
            else:
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(
                        argv,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                except OSError as exc:
                    proc_rc = 127
                    out = f"ERROR launch failed: {exc}"
                else:
                    proc_rc = proc.returncode
                    out = proc.stdout or ""
                dt = time.monotonic() - t0
                durations.append(dt)
                result = extract_result_line(out)
                if result:
                    print(f"{short}: {result}", flush=True)
                else:
                    print(f"{short}: rc={proc_rc}", flush=True)

                if proc_rc == 0:
                    ok += 1
                    status = "ok"
                    last = f"{short}  OK  {result}"
                else:
                    fail += 1
                    status = "fail"
                    last = f"{short}  FAIL rc={proc_rc}  {result}"
                    if fail_fast:
                        write_progression(
                            progression_log,
                            config_name=config_name,
                            started=started,
                            total=len(jobs),
                            done=idx,
                            ok=ok,
                            fail=fail,
                            skipped=skipped,
                            eta_s=0.0,
                            last_line=last,
                        )
                        return 1

                man.write(
                    json.dumps(
                        {
                            "status": status,
                            "series": job.series,
                            "nx": job.nx,
                            "gpus": job.gpus,
                            "overlap": job.overlap,
                            "precision": job.precision,
                            "backend": job.backend,
                            "binary": job.binary,
                            "report": str(report_path),
                            "returncode": proc_rc if status != "dry" else None,
                            "seconds": dt,
                            "result": result,
                        }
                    )
                    + "\n"
                )
                man.flush()

            done = idx
            avg = (sum(durations) / len(durations)) if durations else None
            remaining = len(jobs) - done
            eta = (avg * remaining) if avg is not None else None
            write_progression(
                progression_log,
                config_name=config_name,
                started=started,
                total=len(jobs),
                done=done,
                ok=ok,
                fail=fail,
                skipped=skipped,
                eta_s=eta,
                last_line=last,
            )

    return 1 if fail else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="YAML sweep driver for carbon_benchmark_cg_poisson"
    )
    parser.add_argument("config", type=Path, help="Path to sweep YAML")
    parser.add_argument(
        "--count",
        action="store_true",
        help="Print expanded job count and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print expanded commands without running",
    )
    parser.add_argument("--binary", type=str, default=None, help="Force a single binary")
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="When used with --binary, label for that binary (default: cuda)",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Override out_dir")
    parser.add_argument(
        "--series",
        type=str,
        default=None,
        help="Comma-separated series name filter",
    )
    parser.add_argument(
        "--backends",
        type=str,
        default=None,
        help="Comma-separated backend filter (e.g. cuda or cuda,hip)",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on first non-zero benchmark exit",
    )
    parser.add_argument(
        "--progression-log",
        type=Path,
        default=None,
        help="Progress bar log (default: {out_dir}/progression.log)",
    )
    args = parser.parse_args(argv)

    cfg_path = args.config.resolve()
    if not cfg_path.is_file():
        print(f"config not found: {cfg_path}", file=sys.stderr)
        return 2

    with cfg_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if args.binary:
        be = args.backend or "cuda"
        cfg["binaries"] = {be: args.binary}
        # If axes listed multiple backends, narrow to the forced one unless user
        # only wanted a path override for that backend key.
        axes = dict(cfg.get("axes") or {})
        axes["backend"] = [be]
        cfg["axes"] = axes

    series_filter = None
    if args.series:
        series_filter = {s.strip() for s in args.series.split(",") if s.strip()}
    backend_filter = None
    if args.backends:
        backend_filter = {b.strip() for b in args.backends.split(",") if b.strip()}

    def expand() -> list[Job]:
        expanded = expand_jobs(cfg, series_filter)
        if backend_filter is not None:
            expanded = [j for j in expanded if j.backend in backend_filter]
        return expanded

    jobs = expand()
    if args.count:
        print(len(jobs))
        return 0

    # Shipped configs live at …/cg_experiments/sweep/configs/*.yaml
    sweep_dir = Path(__file__).resolve().parent
    cg_experiments = sweep_dir.parent
    carbon_root = cg_experiments.parent.parent
    under_shipped = cfg_path.is_relative_to(sweep_dir / "configs")

    out_dir = Path(args.out_dir or cfg.get("out_dir") or "./sweep_out")
    if not out_dir.is_absolute():
        base = cg_experiments if under_shipped else Path.cwd()
        out_dir = (base / out_dir).resolve()
    else:
        out_dir = out_dir.resolve()

    # Resolve relative binary paths: as-is, cwd, then carbon repo root.
    binaries = dict(cfg.get("binaries") or {})
    resolved: dict[str, str] = {}
    for be, path in binaries.items():
        p = Path(path)
        candidates = [p, Path.cwd() / p, carbon_root / p]
        hit = next((c for c in candidates if c.is_file()), None)
        resolved[be] = str(hit.resolve()) if hit is not None else str(p)
    cfg["binaries"] = resolved
    jobs = expand()

    progression = args.progression_log or (out_dir / "progression.log")
    return run_jobs(
        jobs,
        out_dir=out_dir,
        config_name=cfg_path.name,
        progression_log=progression,
        fail_fast=args.fail_fast,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
