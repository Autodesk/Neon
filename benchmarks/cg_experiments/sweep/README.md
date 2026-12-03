# CG Poisson YAML sweep

Drive single-process `carbon_benchmark_cg_poisson` from a YAML config: named
**series** × shared **axes** (`nx`, `gpus`, `overlap`, `precision`, `backend`).
`binaries.cuda` / `binaries.hip` select the CUDA vs HIP-on-NVIDIA build.

## Full campaign (`orchestrate.py`)

One host-side script does everything: rebuild both binaries, check they run,
count the jobs, then run `eff_vs_gpus` and `eff_vs_size_g8` (add others with
`--configs`), optionally detached in tmux.

```bash
cd carbon/benchmarks/cg_experiments/sweep

python3 orchestrate.py --steps count          # how many jobs, per config
python3 orchestrate.py --dry-run              # print every docker command
python3 orchestrate.py --tmux cg              # build → verify → count → run, detached
tmux attach -t cg                             # watch (Ctrl-b d to detach)
```

| Step | What it does |
|------|--------------|
| `build` | `cmake --build <tree> --target carbon_benchmark_cg_poisson` in `carbon-cuda:local` (`build/`) and `carbon-hip-nvidia:local` (`build-hip-nvidia/`); configures a tree that has no `CMakeCache.txt` |
| `verify` | Tiny 1-GPU fp32 run of each binary; fails on a stale build without `--precision` |
| `count` | `sweep_cg.py --count` per config |
| `run` | `sweep_cg.py` per config inside `carbon-hip-nvidia:local` (it runs both binaries), as your user so reports stay yours |

Options: `--configs a,b`, `--backends cuda|hip|cuda,hip`, `--steps build,verify,count,run`,
`--skip-build`, `--series a,b`, `--fail-fast`, `--jobs N`, `--sm 80`, `--tmux SESSION`.

The campaign log goes to `../data/sweep_logs/campaign-<timestamp>.log`; each config
still writes its own `progression.log` and `sweep_manifest.jsonl`. Configs keep
running after individual job failures (e.g. the expected 1024³ fp64 OOM on 1 GPU);
only infrastructure errors (docker, missing config) stop the campaign. The host
python needs PyYAML; it is mounted read-only into the run container.

## Quick start (single config)

```bash
cd carbon/benchmarks/cg_experiments/sweep

# How many jobs would run?
./run_sweep.sh configs/eff_vs_gpus.yaml --count

# List every command without launching
./run_sweep.sh configs/eff_vs_gpus.yaml --dry-run

# Run with an explicit CUDA binary (forces backend=cuda)
./run_sweep.sh configs/eff_vs_gpus.yaml \
  --binary /path/to/build/benchmarks/cg/carbon_benchmark_cg_poisson

# Full YAML binaries map (cuda + hip paths must exist or hip jobs are skipped)
./run_sweep.sh configs/fig8_final.yaml
```

Watch progress in another terminal:

```bash
watch -n 2 cat ../data/eff_vs_gpus/progression.log
```

## Layout

| Path | Role |
|------|------|
| `orchestrate.py` | Full campaign: build → verify → count → run (optionally in tmux) |
| `run_sweep.sh` | Wrapper → `sweep_cg.py` |
| `sweep_cg.py` | Load YAML, expand jobs, run / count / dry-run |
| `configs/*.yaml` | Experiment matrices |
| `{out_dir}/{series}/cg-dense-occ-nN-gG-OV-PREC-BACKEND.json` | Per-job report |
| `{out_dir}/progression.log` | Live progress bar |
| `{out_dir}/sweep_manifest.jsonl` | One line per job (ok/fail/skip) |

Relative `out_dir` values are resolved from `cg_experiments/` (parent of `sweep/`).
Relative `binaries.*` paths are resolved from the process cwd — pass absolute
paths or run from the carbon repo / container workdir that matches the YAML.

## How a config works

```text
defaults   → knobs shared by every job (grid, tolerances, hp_halo, …)
binaries   → {cuda: PATH, hip: PATH}
axes       → sweep dimensions: nx, gpus, overlap, precision, backend
series[]   → named families; each overlays defaults and may replace axes lists
```

Expansion:

```text
for series S:
  nx_list = S.nx or axes.nx or [defaults.nx]
  gpus    = S.gpus or axes.gpus
  overlap = S.overlap or axes.overlap
  precs   = S.precision or axes.precision or [fp64]
  backs   = S.backend or axes.backend or [cuda]
  for nx, g, ov, prec, backend in product(...):
    if fused_dots and ov == two-way-extended: skip
    run binaries[backend] with CVD=0..g-1, cube nx^3, --precision prec
```

A **series** is one output subdirectory (and usually one plot panel), not a
single run.

### Shipped configs

| Config | Intent | Approx. jobs |
|--------|--------|--------------|
| `eff_vs_gpus.yaml` | Efficiency vs #GPUs at N=384,512,1024; fp32+fp64; cuda+hip | 2112 |
| `eff_vs_size_g8.yaml` | Efficiency vs size @ 8 GPUs; nx 256…768; fp32+fp64; cuda+hip | 616 |
| `fig8_final.yaml` | OCC Fig.8 @ N=320 fp64; cuda+hip | 352 |

**Note:** N=1024 fp64 on 1×A100-40GB is expected to OOM; failures are recorded
in `sweep_manifest.jsonl`. Missing HIP binary → `skip` (not abort).

## CLI

```text
./run_sweep.sh CONFIG.yaml [options]

  --count               Print job count only (after skip rules)
  --dry-run             Print expanded commands; do not run
  --binary PATH         Force a single binary (narrows backend to --backend)
  --backend NAME        Backend label used with --binary (default: cuda)
  --out-dir DIR         Override YAML out_dir (reports + progression.log)
  --series a,b          Run only these series names
  --backends a,b        Run only these backends (e.g. cuda)
  --fail-fast           Stop on first benchmark failure
  --progression-log P   Default: {out_dir}/progression.log
```

## Progression log

While a sweep runs, `{out_dir}/progression.log` is rewritten after each job:

```text
# cg sweep progression  started=…  config=eff_vs_gpus.yaml
# total=2112  done=42  ok=40  fail=2  skip=0  eta=3h12m
[###-----------------------------]  42/2112  (2.0%)
last: device_graph_fused_cuda n512 g4 standard fp64 cuda  OK  MDOFS=…
```

## Report metrics

Each JSON report (`carbon-cg-report-v1`) includes:

- `results.iteration_ms.mean` — average time per CG iteration (ms)
- `results.mdofs_per_gpu` / `results.mcells_per_sec_per_gpu` — million
  cells/s per GPU (LBM MLUPS/GPU analogue; 1 DOF per cell)
- `config.precision` — `fp32` or `fp64`

## Requirements

- Python 3 + PyYAML (`pip install pyyaml` or use an image that already has it)
- Built `carbon_benchmark_cg_poisson` with `--precision fp32|fp64` support
