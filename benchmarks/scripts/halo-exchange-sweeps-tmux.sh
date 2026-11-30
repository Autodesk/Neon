#!/usr/bin/env bash
#
# benchmarks/scripts/halo-exchange-sweeps-tmux.sh
#
# Runs the full halo exchange sweeps of LBM and CG in a detached tmux session,
# one after the other (both use all GPUs), then draws their plots:
#
#   LBM  lbm-sweep.yml --only halo_exchange,halo_exchange_reference  (120 + 5 runs)
#   CG   cg-sweep.yml  --only halo_exchange,reference                (120 + 5 runs)
#
# Usage:
#   ./benchmarks/scripts/halo-exchange-sweeps-tmux.sh [--only lbm|cg] [--session NAME]
#   ./benchmarks/scripts/halo-exchange-sweeps-tmux.sh --dry-run   # list the runs, no tmux
#   tmux attach -t halo-sweeps                                     # watch; Ctrl-b d detaches
#
# Window "sweep" runs the sweeps and the plotters, window "trace" follows the
# trace.log of each sweep. The console output is also appended to
# benchmarks/{lbm_ldc,cg}/data/console.log. The env vars in FORWARD_VARS
# (FORCE, SKIP_BUILD, RUN_TIMEOUT, ...) are handed to both sweeps; a running
# tmux server would not see them otherwise. Reports that already exist with
# the same settings are skipped, so running this again resumes an interrupted
# sweep. The plots run in PLOT_IMAGE (default carbon-plot:local); PLOT_IMAGE=
# (empty) uses the host's python3 + matplotlib instead.
#
# Killing the tmux session does not stop a run's container: docker ps, then
# docker stop <id>.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
self="${repo_root}/benchmarks/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "${repo_root}"

LBM_CFG="benchmarks/lbm_ldc/scripts/lbm-sweep.yml"
LBM_ONLY="halo_exchange,halo_exchange_reference"
LBM_DATA="benchmarks/lbm_ldc/data"
CG_CFG="benchmarks/cg/scripts/cg-sweep.yml"
CG_ONLY="halo_exchange,reference"
CG_DATA="benchmarks/cg/data"
PLOT_IMAGE="${PLOT_IMAGE-carbon-plot:local}"
FORWARD_VARS=(DRY_RUN FORCE SKIP_BUILD RUNNER RUN_TIMEOUT SM_ARCH WARMUP ITERS_PER_REP REPS
              PLOT_IMAGE)

usage() {
  echo "usage: $0 [--only lbm|cg] [--session NAME] [--dry-run]" >&2
  exit 2
}

banner() {
  printf '\n==================== %s: %s ====================\n' "$(date '+%F %T')" "$1"
}

plot() {
  local plotter="$1" cfg="$2"
  if [[ -n "${PLOT_IMAGE}" ]]; then
    docker run --rm --user "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp \
      -v "${repo_root}:/src" -w /src "${PLOT_IMAGE}" \
      python3 "${plotter}" --config "${cfg}" --only halo_exchange
  else
    python3 "${plotter}" --config "${cfg}" --only halo_exchange
  fi
}

# run_sweep NAME RUNNER CONFIG ONLY DATA_DIR PLOTTER: sweep, then plots; returns the
# sweep's exit status (a plot failure is reported but does not change it).
run_sweep() {
  local name="$1" runner="$2" cfg="$3" only="$4" data="$5" plotter="$6" rc
  banner "${name} sweep (${cfg} --only ${only})"
  mkdir -p "${data}"
  "${runner}" "${cfg}" --only "${only}" 2>&1 | tee -a "${data}/console.log"
  rc=${PIPESTATUS[0]}
  banner "${name} plots"
  plot "${plotter}" "${cfg}" 2>&1 | tee -a "${data}/console.log" ||
    echo "warning: ${name} plots failed" >&2
  return "${rc}"
}

# Body of the tmux "sweep" window.
inner() {
  local which="$1" start lbm_rc=skipped cg_rc=skipped took
  start=$(date +%s)
  set +e
  if [[ "${which}" != "cg" ]]; then
    run_sweep LBM ./benchmarks/lbm_ldc/scripts/lbm-sweep-run.sh "${LBM_CFG}" "${LBM_ONLY}" \
      "${LBM_DATA}" benchmarks/lbm_ldc/scripts/plotting/plot_scaling.py
    lbm_rc=$?
  fi
  if [[ "${which}" != "lbm" ]]; then
    run_sweep CG ./benchmarks/cg/scripts/cg-sweep-run.sh "${CG_CFG}" "${CG_ONLY}" \
      "${CG_DATA}" benchmarks/cg/scripts/plot_cg_scaling.py
    cg_rc=$?
  fi
  took=$(( $(date +%s) - start ))
  banner "done in $((took / 3600))h$(printf '%02d' $((took % 3600 / 60)))m"
  echo "    LBM sweep: exit ${lbm_rc}  (reports ${LBM_DATA}/json, plots ${LBM_DATA}/plots/halo_exchange)"
  echo "    CG sweep:  exit ${cg_rc}  (reports ${CG_DATA}/json, plots ${CG_DATA}/plots/halo_exchange)"
  cat "${LBM_DATA}"/failed-*.txt "${CG_DATA}/failed.txt" 2>/dev/null | sed 's/^/    FAILED: /'
}

which="all"
session="halo-sweeps"
dry_run=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --inner)
      [[ $# -ge 2 ]] || usage
      inner "$2"
      exit 0
      ;;
    --only)
      [[ $# -ge 2 && ( "$2" == "lbm" || "$2" == "cg" ) ]] || usage
      which="$2"
      shift 2
      ;;
    --session)
      [[ $# -ge 2 && "$2" =~ ^[A-Za-z0-9_-]+$ ]] || usage
      session="$2"
      shift 2
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    *) usage ;;
  esac
done

if [[ "${dry_run}" -eq 1 ]]; then
  [[ "${which}" != "cg" ]] &&
    DRY_RUN=1 ./benchmarks/lbm_ldc/scripts/lbm-sweep-run.sh "${LBM_CFG}" --only "${LBM_ONLY}"
  [[ "${which}" != "lbm" ]] &&
    DRY_RUN=1 ./benchmarks/cg/scripts/cg-sweep-run.sh "${CG_CFG}" --only "${CG_ONLY}"
  exit 0
fi

command -v tmux > /dev/null || { echo "error: tmux is not installed" >&2; exit 1; }
if tmux has-session -t "${session}" 2> /dev/null; then
  echo "error: tmux session '${session}' already exists (tmux attach -t ${session}," \
       "or pick another name with --session)" >&2
  exit 1
fi

traces=()
[[ "${which}" != "cg" ]] && traces+=("${LBM_DATA}/trace.log")
[[ "${which}" != "lbm" ]] && traces+=("${CG_DATA}/trace.log")
mkdir -p "${LBM_DATA}" "${CG_DATA}"

cmd="bash $(printf '%q' "${self}") --inner ${which}; exec bash"
env_args=()
for v in "${FORWARD_VARS[@]}"; do
  [[ -n "${!v+x}" ]] && env_args+=("${v}=${!v}")
done
if [[ ${#env_args[@]} -gt 0 ]]; then
  cmd="env $(printf '%q ' "${env_args[@]}")${cmd}"
fi

tmux new-session -d -s "${session}" -n sweep -c "${repo_root}" "${cmd}"
tmux new-window -d -t "${session}" -n trace -c "${repo_root}" \
  "tail -n 40 -F ${traces[0]}"
if [[ ${#traces[@]} -gt 1 ]]; then
  tmux split-window -v -d -t "${session}:trace" -c "${repo_root}" "tail -n 40 -F ${traces[1]}"
fi

echo "==> tmux session '${session}' started (${which}): LBM then CG, then the plots"
echo "    tmux attach -t ${session}     (windows 'sweep' and 'trace'; Ctrl-b d detaches)"
echo "    console logs: ${LBM_DATA}/console.log, ${CG_DATA}/console.log"
