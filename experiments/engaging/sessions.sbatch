#!/bin/bash
# Replay the agent sessions' final policies (policies/sessions/*_final.py) next to default SCIP, on one node:
# 6 lot-sizing instances x 10 seeds x (noop + each session policy), 60 s CPU each. ~15 min with 14 at a time.
# Submitted by `remote.sh launch sessions`; results/bench_sessions.csv, then tables and figures.
#SBATCH -J agentic-bnb-sessions
#SBATCH -p mit_normal
#SBATCH --account=mit_general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/sessions-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge
source activate agentic-bnb
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # the runner and harness live in src/agentbnb
JOBS="${JOBS:-14}"
{ echo "host: $(hostname)"; echo "date: $(date)"; echo "jobs: $JOBS"; lscpu | grep -E "Model name|^CPU\(s\)"; \
  echo "slurm job: $SLURM_JOB_ID, cpus: $SLURM_CPUS_PER_TASK"; } > results/machine_sessions.txt
python -m agentbnb.runner bench_sessions --jobs "$JOBS" --seeds 0-9 --time-limit 60 \
  --policies policies/noop.py policies/sessions/*_final.py --instances instances/ls_15_30_s{1..6}.mps
python analysis/report/make_tables.py > logs/tables-sessions.log
python analysis/report/make_figures.py
echo "done $(date)"
