#!/usr/bin/env bash
# Run a cg_poisson YAML sweep.
#
# Usage:
#   ./run_sweep.sh configs/eff_vs_gpus.yaml [--count|--dry-run|…]
#
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
exec python3 "$HERE/sweep_cg.py" "$@"
