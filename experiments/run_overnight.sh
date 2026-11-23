#!/usr/bin/env bash
# Everything for the final report that needs hours of CPU, in the right order, for one overnight run.
#   1. the incremental benchmark (timing-sensitive: runs first, alone, JOBS at a time)   ~95 min
#   2. proven optima for the six lot-sizing instances, JOBS at a time, 2 h CPU limit each  up to ~4 h
#   3. absorption with column-generation multipliers (E4), plain LP and (l,S) start      ~1-2 h
#   4. every table and figure                                                            seconds
# Leave the machine idle and plugged in. Safe to interrupt and re-run: finished runs are skipped.
#
# Usage: experiments/run_overnight.sh [JOBS=3]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
JOBS="${1:-3}"
PY="${PYTHON:-.venv/bin/python}"   # on Engaging: PYTHON=python inside the conda env (experiments/engaging/)
command -v "$PY" >/dev/null || { echo "no python at $PY: run 'uv sync --extra report' or set PYTHON"; exit 1; }
export PYTHON="$PY"
mkdir -p runs
# numpy/HiGHS must not start their own threads: every solve gets one core
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
{ echo "host: $(hostname)"; echo "date: $(date)"; echo "jobs: $JOBS"
  (lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread|Socket") || sysctl -n machdep.cpu.brand_string 2>/dev/null
  echo "slurm job: ${SLURM_JOB_ID:-none}, cpus: ${SLURM_CPUS_PER_TASK:-n/a}"; } > results/machine.txt

echo "== 1/4 benchmark  $(date)"
experiments/run_benchmark.sh "$JOBS" 2>&1 | tee runs/benchmark.log

echo "== 2/4 optima  $(date)"
todo=()
for s in 1 2 3 4 5 6; do
  "$PY" - "ls_15_30_s$s" <<'EOF' || todo+=("instances/ls_15_30_s$s.mps")
import json, sys, pathlib
f = pathlib.Path("results/optima.json")
sys.exit(0 if f.exists() and sys.argv[1] in json.loads(f.read_text()) else 1)
EOF
done
if [ ${#todo[@]} -gt 0 ]; then
  printf '%s\n' "${todo[@]}" | xargs -P "$JOBS" -n 1 "$PY" experiments/solve_optima.py --time-limit 7200 2>&1 | tee runs/optima.log
fi

echo "== 3/4 absorption (column generation)  $(date)"
# rounds, pricing time limit (s), CG iterations per window; results overwrite results/absorb/logcg_*.json
PYABS="$(command -v "$PY" | sed "s#^\([^/]\)#$REPO/\1#")"   # absolute path: the step runs from analysis/absorb
if [ ! -f runs/absorb_cg.done ]; then
  (cd analysis/absorb && \
   "$PYABS" iterate_cg.py --instance ../../instances/ls_15_30_s1.mps --out ../../results/absorb plain 4 2 80 && \
   "$PYABS" iterate_cg.py --instance ../../instances/ls_15_30_s1.mps --out ../../results/absorb ls 2 2 80) \
   2>&1 | tee runs/absorb_cg.log && touch runs/absorb_cg.done
fi

echo "== 4/4 tables and figures  $(date)"
"$PY" analysis/report/make_tables.py > runs/tables.log
"$PY" analysis/report/make_figures.py
echo "done  $(date). Tables: results/tables/  Figures: results/figures/"
