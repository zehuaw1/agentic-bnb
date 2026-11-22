#!/usr/bin/env bash
# Incremental benchmark (frozen-policy replay) for the final report. No LLM calls: the agent-written
# policies are replayed as plain code, so this measures what each element of the policy does by itself.
#
#   lot sizing, 6 instances x 10 seeds, 60 s CPU each, arms:
#     noop          default SCIP through the same harness (the baseline and the noise floor)
#     ls_root_only  + agent (l,S) cuts at the root only
#     ls_all_nodes  + agent (l,S) cuts at every node
#     window_v4     + agent Lagrangian time-window cuts (root, with in-solve subproblem solves)
#   facility location, 2 instances x 10 seeds: noop vs cfl_v2
#
# 280 runs; about 95 min at 3 at a time on an idle machine. Interrupt and re-run to resume.
# Results: results/bench_ls.csv and results/bench_cfl.csv, then `python analysis/report/make_tables.py`.
#
# Usage: experiments/run_benchmark.sh [JOBS=3] [SEEDS=0-9] [TIME_LIMIT=60]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
JOBS="${1:-3}"; SEEDS="${2:-0-9}"; TLIM="${3:-60}"
read -r -a PY <<< "${PYTHON:-.venv/bin/python}"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

need=(instances/ls_15_30_s{1..6}.mps instances/cfl_60_200_1.6.mps instances/cfl_80_200_1.3.mps)
for f in "${need[@]}"; do
  [ -f "$f" ] || { echo "making instances"; PYTHON="${PY[*]}" SKIP_LP=1 experiments/make_instances.sh; break; }
done

"${PY[@]}" -m agentbnb.runner bench_ls --jobs "$JOBS" --seeds "$SEEDS" --time-limit "$TLIM" \
  --policies policies/noop.py policies/lot_sizing/ls_root_only.py policies/lot_sizing/ls_all_nodes.py \
             policies/lot_sizing/window_v4.py \
  --instances instances/ls_15_30_s{1..6}.mps

"${PY[@]}" -m agentbnb.runner bench_cfl --jobs "$JOBS" --seeds "$SEEDS" --time-limit "$TLIM" \
  --policies policies/noop.py policies/facility_location/cfl_v2.py \
  --instances instances/cfl_60_200_1.6.mps instances/cfl_80_200_1.3.mps
