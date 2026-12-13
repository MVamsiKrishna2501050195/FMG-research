#!/usr/bin/env bash
# Run the complete fmg-v2 grid on any machine (resumable: re-run to continue).
# Usage: bash scripts/run_full.sh [workers] [budget-minutes]
#   workers: concurrent units (default 1; ~4 is safe on an 8-core / 16 GB laptop)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
WORKERS=${1:-1}
BUDGET=${2:-100000}
$PY -m pytest -q tests
for d in Adult COMPAS German Taiwan ACSIncome-3S; do $PY scripts/build_cache.py "$d"; done
$PY scripts/run_full.py --workers "$WORKERS" --budget-minutes "$BUDGET" --rss-limit-mb 3000 --as-limit-mb 6000 --retry-failed
$PY scripts/progress.py --speedup 1
