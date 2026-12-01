#!/usr/bin/env bash
# usage (from carbon/build, results mounted at /out): bash sweep_executor.sh
#   then: python3 plot_executor.py <sweep dir> <Neon Poisson/A100 dir> A100 out.png
# N=320 Fig.8 sweep: {host, device} scalars x {node, graph} executor x 1..8 GPUs x 4 OCC modes.
set -euo pipefail
B=./benchmarks/cg/carbon_benchmark_cg_poisson
COMMON="--grid dense --nx 320 --ny 320 --nz 320 --max_iter 350 --warmup 50 --reps 3 --tol_rel 1e-30 --tol_abs 1e-30 --hp-halo"
for sc in host device; do
  for ex in node graph; do
    OUT=/out/sweep/${sc}_${ex}
    mkdir -p "$OUT"
    for g in 1 2 3 4 5 6 7 8; do
      export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((g-1)))
      for ov in none standard extended two-way-extended; do
        tag=${ov//-/_}
        name="cg-dense-occ-n320-g${g}-${tag}"
        line=$("$B" $COMMON --scalars "$sc" --executor "$ex" --overlap "$ov" \
          --label "${name}-${sc}-${ex}" --report "${OUT}/${name}.json" 2>&1 \
          | grep -E "MDOFS=|ERROR|numerical" | tail -1 || true)
        echo "${sc} ${ex} g${g} ${tag}: ${line##*]: }"
      done
    done
  done
done
echo "SWEEP_DONE"
