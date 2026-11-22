#!/usr/bin/env bash
# Regenerate every instance used in the pilots into instances/ (or $1).
# Set PYTHON to choose the interpreter (default: python; "uv run python" also works).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$REPO/instances}"
read -r -a PY <<< "${PYTHON:-python}"   # an array, so a command with spaces runs as a command
G="$REPO/generators"
mkdir -p "$OUT"

# Lot sizing (generators/lot_sizing.py N T SEED UTIL OUT)
# in-loop session instance (seed 1) and replay instances (seeds 2-6), same size and utilisation
for s in 1 2 3 4 5 6; do "${PY[@]}" "$G/lot_sizing.py" 15 30 $s 0.92 "$OUT/ls_15_30_s$s.mps"; done
# calibration sizes (seed 1). The first three were originally made with an earlier generator whose big-M
# in x <= M y was looser; data, objective and all other rows are identical, only the VUB coefficients differ.
"${PY[@]}" "$G/lot_sizing.py" 8 15 1 0.8 "$OUT/ls_8_15_s1_u0.8.mps"
"${PY[@]}" "$G/lot_sizing.py" 10 20 1 0.85 "$OUT/ls_10_20_s1_u0.85.mps"
"${PY[@]}" "$G/lot_sizing.py" 12 24 1 0.9 "$OUT/ls_12_24_s1_u0.9.mps"
"${PY[@]}" "$G/lot_sizing.py" 20 30 1 0.95 "$OUT/ls_20_30_s1_u0.95.mps"

# Capacitated facility location (generators/facility_location.py I J SEED OUT [CAP_RATIO=3.0])
"${PY[@]}" "$G/facility_location.py" 60 200 1 "$OUT/cfl_60_200_1.6.mps" 1.6   # in-loop pilot instance
"${PY[@]}" "$G/facility_location.py" 30 120 1 "$OUT/cfl_30_120.mps"
"${PY[@]}" "$G/facility_location.py" 50 150 1 "$OUT/cfl_50_150.mps"
"${PY[@]}" "$G/facility_location.py" 80 200 1 "$OUT/cfl_80_200_1.3.mps" 1.3

# Production-distribution LP for the warm-start pilot (12552 rows, 39036 cols, ~7 MB); skip with SKIP_LP=1
[ "${SKIP_LP:-0}" = 1 ] && exit 0
"${PY[@]}" "$G/lp_production_distribution.py" 6 14 70 22 12 4 1 "$OUT/lp_pd_s1.mps"
