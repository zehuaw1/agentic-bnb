#!/bin/bash
# Runs on Engaging (called by from_mac.sh through ssh; also usable directly after logging in):
#   bash -l ~/agentic-bnb/experiments/engaging/remote.sh launch|status
# launch: makes the conda env and the instances the first time, then submits run.sbatch (never twice).
# status: queue, progress counts and the end of the newest log.
set -eo pipefail
cd ~/agentic-bnb
module load miniforge
if ! conda env list | grep -q '^agentic-bnb '; then
  echo ">>> First run: creating the conda env agentic-bnb (a few minutes)"
  conda create -y -q -n agentic-bnb python=3.12
  source activate agentic-bnb
  pip install -q "pyscipopt>=6.3" "highspy>=1.15" numpy scipy "matplotlib>=3.8"
else
  source activate agentic-bnb
fi
mkdir -p logs runs
case "${1:-}" in
  launch)
    python -c "import pyscipopt, highspy, matplotlib; print('env ok: SCIP via pyscipopt', pyscipopt.__version__)"
    if [ ! -f instances/ls_15_30_s6.mps ] || [ ! -f instances/cfl_80_200_1.3.mps ]; then
      echo ">>> Making instances"
      PYTHON=python SKIP_LP=1 experiments/make_instances.sh > /dev/null
    fi
    if squeue -h -u "$USER" -n agentic-bnb | grep -q .; then
      echo ">>> A job is already queued or running; not submitting another:"
    else
      sbatch --export=ALL experiments/engaging/run.sbatch
    fi
    squeue -u "$USER"
    ;;
  status)
    squeue -u "$USER"
    echo ">>> Benchmark runs finished: lot sizing $(ls runs/bench_ls/*/final.json 2>/dev/null | wc -l)/240," \
         "facility location $(ls runs/bench_cfl/*/final.json 2>/dev/null | wc -l)/40"
    python - <<'PY'
import json, pathlib
f = pathlib.Path("results/optima.json")
d = json.loads(f.read_text()) if f.exists() else {}
print(">>> Optima:", {k: f"{v['status']}, gap {100 * v['gap']:.3f}%" for k, v in sorted(d.items())} or "none yet")
PY
    [ -f runs/absorb_cg.done ] && echo ">>> E4 column generation: done" || echo ">>> E4 column generation: not done"
    LOG="$(ls -t logs/overnight-*.out 2>/dev/null | head -1 || true)"
    if [ -n "$LOG" ]; then echo ">>> $LOG"; tail -n 15 "$LOG"; else echo "(no log yet)"; fi
    ;;
  *)
    echo "usage: remote.sh launch|status" >&2
    exit 2
    ;;
esac
