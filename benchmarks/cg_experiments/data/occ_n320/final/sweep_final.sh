#!/usr/bin/env bash
# Final N=320 Fig.8: host/device x node/graph, plus device fused-dots (graph).
set -euo pipefail
B=./benchmarks/cg/carbon_benchmark_cg_poisson
COMMON="--grid dense --nx 320 --ny 320 --nz 320 --max_iter 350 --warmup 50 --reps 3 --tol_rel 1e-30 --tol_abs 1e-30 --hp-halo"
run_one() {
  local sc=$1 ex=$2 extra=$3 tagdir=$4
  local OUT=/out/sweep_final/$tagdir
  mkdir -p "$OUT"
  for g in 1 2 3 4 5 6 7 8; do
    export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((g-1)))
    for ov in none standard extended two-way-extended; do
      tag=${ov//-/_}
      name="cg-dense-occ-n320-g${g}-${tag}"
      line=$("$B" $COMMON --scalars "$sc" --executor "$ex" $extra --overlap "$ov" \
        --label "${name}-${tagdir}" --report "${OUT}/${name}.json" 2>&1 \
        | grep -E "MDOFS=|ERROR|numerical" | tail -1 || true)
      echo "${tagdir} g${g} ${tag}: ${line##*]: }"
    done
  done
}
run_one host node "" host_node
run_one host graph "" host_graph
run_one device node "" device_node
run_one device graph "" device_graph
run_one device graph "--fused-dots" device_graph_fused
echo "FINAL_SWEEP_DONE"
