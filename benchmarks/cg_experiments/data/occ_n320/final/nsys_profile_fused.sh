#!/usr/bin/env bash
# nsys profiles for the Fig.8 fused graph-level panel (± Skeleton CUDA graphs).
#
# Usage (inside carbon-cuda container with nsys mounted at /nsys, build at /src/build):
#   bash /sweep/nsys_profile_fused.sh
#
# Env overrides:
#   OUT          output dir (default /prof)
#   MAX_ITER     total CG iters (default 250; must be even with device scalars)
#   WARMUP       warmup iters (default 50; must be even) → timed = MAX_ITER-WARMUP (>=100)
#   OVERLAP      none|standard|extended (default standard)
#   NSYS         nsys binary (default /nsys/target-linux-x64/nsys)
#   GRAPH_TRACE  graph|node (default node). Applied when the run uses --cuda-graph.
#                "node" expands graph kernels for nsys_gpu_breakdown.py; "graph"
#                keeps the default collapsed granularity.
#
# CUDA-graph captures need --cuda-graph-trace=node so CUPTI records per-node kernels
# (default nsys "graph" granularity collapses work and empties nsys_gpu_breakdown.py).
set -euo pipefail

B=${B:-./benchmarks/cg/carbon_benchmark_cg_poisson}
OUT=${OUT:-/prof}
MAX_ITER=${MAX_ITER:-250}
WARMUP=${WARMUP:-50}
OVERLAP=${OVERLAP:-standard}
NSYS=${NSYS:-/nsys/target-linux-x64/nsys}
GRAPH_TRACE=${GRAPH_TRACE:-node}

COMMON=(
  --grid dense --nx 320 --ny 320 --nz 320
  --max_iter "$MAX_ITER" --warmup "$WARMUP" --reps 1
  --tol_rel 1e-30 --tol_abs 1e-30
  --scalars device --overlap "$OVERLAP" --fused-dots --hp-halo --executor graph
)

mkdir -p "$OUT"

profile_one() {
  local tag=$1
  shift
  local extra=("$@")
  local nsys_extra=()
  # Expand CUDA graph nodes when the app builds/replays a graph.
  for a in "${extra[@]}"; do
    if [[ "$a" == "--cuda-graph" ]]; then
      nsys_extra=(--cuda-graph-trace="$GRAPH_TRACE")
      break
    fi
  done

  echo "===== nsys ${tag} (nsys_extra=${nsys_extra[*]:-none}) ====="
  rm -f "${OUT}/${tag}".{qdstrm,nsys-rep,sqlite,json,log}
  "$NSYS" profile \
    -t cuda,nvtx,osrt -s none --cpuctxsw=none \
    "${nsys_extra[@]}" \
    -o "${OUT}/${tag}" --force-overwrite true \
    "$B" "${COMMON[@]}" "${extra[@]}" \
      --label "$tag" --report "${OUT}/${tag}.json" \
    2>&1 | tee "${OUT}/${tag}.log" | grep -E "MDOFS=|ERROR|failed|STOPPED|iteration ms" || true
  "$NSYS" export -t sqlite --force-overwrite true \
    -o "${OUT}/${tag}.sqlite" "${OUT}/${tag}.nsys-rep"
}

profile_one "fused_${OVERLAP}" 
profile_one "fused_${OVERLAP}_cuda" --cuda-graph
echo "NSYS_FUSED_PROFILE_DONE out=${OUT}"
