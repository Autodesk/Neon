#!/usr/bin/env python3
"""End-to-end CG sweep campaign: build -> verify -> count -> run.

Runs on the host and drives docker:

  build   cmake --build carbon_benchmark_cg_poisson in each backend's image
          (configures the build tree first if it has no CMakeCache.txt)
  verify  tiny 1-GPU fp32 run of each binary (catches stale builds without
          --precision, missing libraries, no visible GPU)
  count   expanded job count per config (host-side sweep_cg.py --count)
  run     sweep_cg.py per config inside one container that can launch every
          requested backend's binary, as the calling user

  python3 orchestrate.py                         # everything, default configs
  python3 orchestrate.py --tmux cg               # same, detached in tmux
  python3 orchestrate.py --steps count           # just the job counts
  python3 orchestrate.py --configs fig8_final --backends cuda --skip-build
  python3 orchestrate.py --dry-run               # print commands only

See README.md for the sweep model itself.
"""

# This tool shells out to docker, tmux and nvidia-smi by design. Every call
# uses an argv list (never shell=True), and every user-supplied value is
# checked against an allow-list or a strict regex before it reaches a command.

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TextIO

SWEEP_DIR = Path(__file__).resolve().parent
CG_EXPERIMENTS = SWEEP_DIR.parent
CARBON_ROOT = CG_EXPERIMENTS.parent.parent
CONFIG_DIR = SWEEP_DIR / "configs"
LOG_DIR = CG_EXPERIMENTS / "data" / "sweep_logs"

TARGET = "carbon_benchmark_cg_poisson"
STEPS = ("build", "verify", "count", "run")
DEFAULT_CONFIGS = ("eff_vs_gpus", "eff_vs_size_g8")
CONTAINER_SRC = "/src"
CONTAINER_SWEEP = f"{CONTAINER_SRC}/benchmarks/cg_experiments/sweep"

_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")

# Lines of the NVIDIA container banner printed on every `docker run`.
_BANNER_RE = re.compile(
    r"^(=+|== CUDA ==|CUDA Version .*|Container image Copyright.*|"
    r"This container image and its contents.*|By pulling and using.*|"
    r"https://developer\.nvidia\.com/.*|A copy of this license.*)$"
)


@dataclass(frozen=True)
class Backend:
    name: str
    image: str
    build_dir: str
    configure_flags: tuple[str, ...]  # "{sm}" is replaced by the GPU arch

    @property
    def binary(self) -> str:
        return f"{CONTAINER_SRC}/{self.build_dir}/benchmarks/cg/{TARGET}"


BACKENDS = {
    "cuda": Backend(
        name="cuda",
        image="carbon-cuda:local",
        build_dir="build",
        configure_flags=("-DCARBON_BACKEND=Cuda", "-DCMAKE_CUDA_ARCHITECTURES={sm}"),
    ),
    "hip": Backend(
        name="hip",
        image="carbon-hip-nvidia:local",
        build_dir="build-hip-nvidia",
        configure_flags=(
            "-DCARBON_BACKEND=Hip",
            "-DCMAKE_HIP_PLATFORM=nvidia",
            "-DCMAKE_HIP_ARCHITECTURES={sm}",
            "-DCARBON_ROCM_PATH=/opt/rocm",
        ),
    ),
}


class CampaignError(RuntimeError):
    pass


class Log:
    """Write every line to stdout and to the campaign log file."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh: TextIO = path.open("a", encoding="utf-8")

    def __call__(self, line: str = "") -> None:
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def section(self, title: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self("")
        self(f"=== [{stamp}] {title} ===")

    def close(self) -> None:
        self._fh.close()


def run_cmd(argv: list[str], log: Log, *, dry_run: bool, capture: bool = False) -> tuple[int, str]:
    """Run @p argv, streaming its output (minus the NVIDIA banner) into @p log."""
    log("$ " + shlex.join(argv))
    if dry_run:
        return 0, ""
    captured: list[str] = []
    try:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except OSError as exc:
        raise CampaignError(f"cannot launch {argv[0]!r}: {exc}") from exc
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\n")
        if not line.strip() or _BANNER_RE.match(line.strip()):
            continue
        if capture:
            captured.append(line)
        log("  " + line)
    return proc.wait(), "\n".join(captured)


def docker_base(image: str, *, gpus: bool, as_user: bool, extra: list[str] | None = None) -> list[str]:
    argv = ["docker", "run", "--rm"]
    if gpus:
        argv += ["--gpus", "all"]
    if as_user:
        argv += ["--user", f"{os.getuid()}:{os.getgid()}"]
    argv += ["-v", f"{CARBON_ROOT}:{CONTAINER_SRC}"]
    argv += extra or []
    return argv + [image]


def detect_sm() -> str:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    first = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
    if out.returncode != 0 or not re.fullmatch(r"\d+\.\d+", first):
        raise CampaignError("could not detect GPU arch via nvidia-smi; pass --sm (e.g. 80)")
    return first.replace(".", "")


def require_images(images: list[str], log: Log) -> None:
    for image in dict.fromkeys(images):
        rc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            check=False,
        ).returncode
        if rc != 0:
            raise CampaignError(
                f"docker image {image} not found (build it with "
                f"carbon/scripts/docker-build-all.sh)"
            )
        log(f"image ok: {image}")


# ---- steps ------------------------------------------------------------------


def step_build(backends: list[Backend], args: argparse.Namespace, log: Log) -> None:
    sm = args.sm
    for be in backends:
        log.section(f"build {be.name} ({be.build_dir})")
        build_dir = f"{CONTAINER_SRC}/{be.build_dir}"
        if not (CARBON_ROOT / be.build_dir / "CMakeCache.txt").is_file():
            if sm is None:
                sm = detect_sm()
            flags = [f.format(sm=sm) for f in be.configure_flags]
            argv = docker_base(be.image, gpus=False, as_user=False) + [
                "cmake", "-S", CONTAINER_SRC, "-B", build_dir, "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release", *flags,
            ]
            rc, _ = run_cmd(argv, log, dry_run=args.dry_run)
            if rc != 0:
                raise CampaignError(f"configure of {be.build_dir} failed (rc={rc})")
        # Builds run as root: the existing build trees contain root-owned objects.
        argv = docker_base(be.image, gpus=False, as_user=False) + [
            "cmake", "--build", build_dir, "--target", TARGET, f"-j{args.jobs}",
        ]
        t0 = time.monotonic()
        rc, _ = run_cmd(argv, log, dry_run=args.dry_run)
        if rc != 0:
            raise CampaignError(f"build of {be.name} failed (rc={rc})")
        log(f"build {be.name} ok in {time.monotonic() - t0:.0f}s")


def step_verify(backends: list[Backend], run_image: str, args: argparse.Namespace, log: Log) -> None:
    for be in backends:
        log.section(f"verify {be.name}")
        argv = docker_base(
            run_image, gpus=True, as_user=True, extra=["-e", "CUDA_VISIBLE_DEVICES=0"]
        ) + [
            be.binary, "--precision", "fp32", "--nx", "16", "--ny", "16", "--nz", "16",
            "--max_iter", "4", "--warmup", "0", "--tol_rel", "1e-30", "--tol_abs", "1e-30",
        ]
        rc, out = run_cmd(argv, log, dry_run=args.dry_run, capture=True)
        if args.dry_run:
            continue
        if rc != 0 or "MDOFS=" not in out:
            hint = ""
            if "--precision" in out and "MDOFS=" not in out:
                hint = " (binary predates --precision: rerun without --skip-build)"
            raise CampaignError(f"verify of {be.name} failed (rc={rc}){hint}")
        log(f"verify {be.name} ok")


def sweep_flags(args: argparse.Namespace) -> list[str]:
    flags = ["--backends", ",".join(args.backends)]
    if args.series:
        flags += ["--series", ",".join(args.series)]
    if args.fail_fast:
        flags.append("--fail-fast")
    return flags


def step_count(configs: list[str], args: argparse.Namespace, log: Log) -> dict[str, int]:
    log.section("count")
    counts: dict[str, int] = {}
    for name in configs:
        argv = [
            sys.executable, str(SWEEP_DIR / "sweep_cg.py"),
            str(CONFIG_DIR / f"{name}.yaml"), "--count", *sweep_flags(args),
        ]
        out = subprocess.run(argv, capture_output=True, text=True, check=False)
        if out.returncode != 0 or not out.stdout.strip().isdigit():
            raise CampaignError(f"count of {name} failed: {out.stderr.strip() or out.stdout.strip()}")
        counts[name] = int(out.stdout.strip())
        log(f"{name:<18} {counts[name]:>6} jobs")
    log(f"{'total':<18} {sum(counts.values()):>6} jobs")
    return counts


def out_dir_for(name: str) -> Path | None:
    try:
        import yaml
    except ImportError:
        return None
    cfg = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8")) or {}
    out = Path(cfg.get("out_dir") or "./sweep_out")
    return out if out.is_absolute() else (CG_EXPERIMENTS / out).resolve()


def check_writable(out_dir: Path) -> None:
    """Fail early if a previous root-owned run left files the user cannot overwrite."""
    if not out_dir.exists():
        return
    blocked = [out_dir] if not os.access(out_dir, os.W_OK) else []
    for child in out_dir.iterdir():
        if (child.is_dir() or child.name in {"progression.log", "sweep_manifest.jsonl"}) and not os.access(child, os.W_OK):
            blocked.append(child)
    if blocked:
        listing = "\n  ".join(str(p) for p in blocked[:10])
        raise CampaignError(
            f"not writable by uid {os.getuid()} (left by a root run?):\n  {listing}\n"
            f"fix: docker run --rm -v {CARBON_ROOT}:/src <image> chown -R "
            f"{os.getuid()}:{os.getgid()} /src/{out_dir.relative_to(CARBON_ROOT)}"
        )


def yaml_mount() -> list[str]:
    try:
        import yaml
    except ImportError as exc:
        raise CampaignError("host python needs PyYAML (pip install pyyaml)") from exc
    pkg = Path(yaml.__file__).resolve().parent
    return ["-v", f"{pkg}:/pyyaml/yaml:ro", "-e", "PYTHONPATH=/pyyaml"]


def step_run(configs: list[str], run_image: str, args: argparse.Namespace, log: Log) -> dict[str, int]:
    results: dict[str, int] = {}
    for name in configs:
        log.section(f"run {name}")
        out_dir = out_dir_for(name)
        if out_dir is not None:
            check_writable(out_dir)
            log(f"progress: {out_dir / 'progression.log'}")
        argv = docker_base(
            run_image, gpus=True, as_user=True, extra=[*yaml_mount(), "-w", CONTAINER_SWEEP]
        ) + ["python3", "sweep_cg.py", f"configs/{name}.yaml", *sweep_flags(args)]
        t0 = time.monotonic()
        rc, _ = run_cmd(argv, log, dry_run=args.dry_run)
        results[name] = rc
        log(f"run {name} finished rc={rc} in {(time.monotonic() - t0) / 60:.1f} min")
        if rc not in (0, 1):
            raise CampaignError(f"sweep {name} aborted (rc={rc}); not a benchmark failure")
        if rc == 1 and args.fail_fast:
            raise CampaignError(f"sweep {name} had failures and --fail-fast is set")
    return results


def summarize(results: dict[str, int], log: Log) -> None:
    log.section("summary")
    for name, rc in results.items():
        status = "all ok" if rc == 0 else "some jobs failed (see sweep_manifest.jsonl)"
        log(f"{name}: {status}")
        out_dir = out_dir_for(name)
        prog = out_dir / "progression.log" if out_dir else None
        if prog and prog.is_file():
            for line in prog.read_text(encoding="utf-8").splitlines()[1:3]:
                log(f"  {line}")


# ---- CLI ----------------------------------------------------------------------


def csv_list(value: str) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    for item in items:
        if not _NAME_RE.fullmatch(item):
            raise argparse.ArgumentTypeError(f"invalid name {item!r}")
    return items


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    available = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
    p = argparse.ArgumentParser(
        description="Build, verify, count and run the cg_poisson YAML sweeps.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"available configs: {', '.join(available)}",
    )
    p.add_argument("--configs", type=csv_list, default=list(DEFAULT_CONFIGS),
                   help=f"comma-separated config names (default: {','.join(DEFAULT_CONFIGS)})")
    p.add_argument("--backends", type=csv_list, default=["cuda", "hip"],
                   help="comma-separated backends to build and run (default: cuda,hip)")
    p.add_argument("--steps", type=csv_list, default=list(STEPS),
                   help=f"comma-separated subset of {','.join(STEPS)} (default: all)")
    p.add_argument("--skip-build", action="store_true", help="drop the build step")
    p.add_argument("--series", type=csv_list, default=None, help="only these series")
    p.add_argument("--fail-fast", action="store_true", help="stop at the first failing job")
    p.add_argument("--dry-run", action="store_true", help="print commands, run nothing (count still runs)")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 8, help="build parallelism")
    p.add_argument("--sm", type=str, default=None,
                   help="GPU arch for configuring a missing build tree (default: nvidia-smi)")
    p.add_argument("--tmux", type=str, default=None, metavar="SESSION",
                   help="relaunch this campaign detached in a new tmux session")
    p.add_argument("--log-file", type=Path, default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    unknown = [c for c in args.configs if c not in available]
    if unknown:
        p.error(f"unknown config(s) {unknown}; available: {available}")
    bad = [b for b in args.backends if b not in BACKENDS]
    if bad:
        p.error(f"unknown backend(s) {bad}; available: {sorted(BACKENDS)}")
    bad = [s for s in args.steps if s not in STEPS]
    if bad:
        p.error(f"unknown step(s) {bad}; available: {list(STEPS)}")
    if args.skip_build:
        args.steps = [s for s in args.steps if s != "build"]
    if args.sm is not None and not re.fullmatch(r"\d{2,3}", args.sm):
        p.error("--sm must look like 80 or 90")
    if args.jobs < 1:
        p.error("--jobs must be >= 1")
    if args.tmux is not None and not _NAME_RE.fullmatch(args.tmux):
        p.error("--tmux session name may only use letters, digits, '_', '.', '-'")
    return args


def child_argv(args: argparse.Namespace, log_file: Path) -> list[str]:
    """Rebuild the command line for the tmux child (everything except --tmux)."""
    argv = [sys.executable, str(Path(__file__).resolve()),
            "--configs", ",".join(args.configs),
            "--backends", ",".join(args.backends),
            "--steps", ",".join(args.steps),
            "--jobs", str(args.jobs),
            "--log-file", str(log_file)]
    if args.series:
        argv += ["--series", ",".join(args.series)]
    if args.fail_fast:
        argv.append("--fail-fast")
    if args.dry_run:
        argv.append("--dry-run")
    if args.sm:
        argv += ["--sm", args.sm]
    return argv


def launch_in_tmux(args: argparse.Namespace, log_file: Path) -> int:
    if subprocess.run(["tmux", "has-session", "-t", args.tmux],
                      capture_output=True, check=False).returncode == 0:
        print(f"tmux session {args.tmux!r} already exists (tmux attach -t {args.tmux})", file=sys.stderr)
        return 2
    command = shlex.join(child_argv(args, log_file))
    rc = subprocess.run(["tmux", "new-session", "-d", "-s", args.tmux, "-c", str(CARBON_ROOT), command],
                        check=False).returncode
    if rc != 0:
        print("failed to start tmux session", file=sys.stderr)
        return rc
    # Keep the pane (and its final summary) after the campaign exits.
    subprocess.run(["tmux", "set-option", "-t", args.tmux, "remain-on-exit", "on"], check=False)
    print(f"started tmux session {args.tmux!r}")
    print(f"  attach : tmux attach -t {args.tmux}   (detach: Ctrl-b d)")
    print(f"  log    : {log_file}")
    print(f"  stop   : tmux kill-session -t {args.tmux}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = args.log_file or (LOG_DIR / f"campaign-{stamp}.log")
    if args.tmux:
        return launch_in_tmux(args, log_file)

    log = Log(log_file)
    backends = [BACKENDS[b] for b in args.backends]
    # The HIP-on-NVIDIA image can launch both the CUDA and the HIP binary.
    run_image = BACKENDS["hip"].image if "hip" in args.backends else BACKENDS["cuda"].image
    log.section(f"cg sweep campaign  steps={','.join(args.steps)}  "
                f"configs={','.join(args.configs)}  backends={','.join(args.backends)}")
    log(f"log file: {log_file}")
    try:
        if not args.dry_run and any(s in args.steps for s in ("build", "verify", "run")):
            require_images([be.image for be in backends] + [run_image], log)
        if "build" in args.steps:
            step_build(backends, args, log)
        if "verify" in args.steps:
            step_verify(backends, run_image, args, log)
        if "count" in args.steps:
            step_count(args.configs, args, log)
        if "run" in args.steps:
            results = step_run(args.configs, run_image, args, log)
            if not args.dry_run:
                summarize(results, log)
    except CampaignError as exc:
        log(f"ERROR: {exc}")
        log.close()
        return 1
    except KeyboardInterrupt:
        log("interrupted")
        log.close()
        return 130
    log.section("campaign done")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
