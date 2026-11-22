#!/bin/bash
# Run experiments/run_overnight.sh on MIT's Engaging cluster: one node, so every arm runs on the same CPU.
#
# Setup once on a login node (compute nodes may have no internet):
#   curl -LsSf https://astral.sh/uv/install.sh | sh      # installs uv into ~/.local/bin
#   cd agentic-bnb && uv sync --extra report
#   PYTHON=.venv/bin/python SKIP_LP=1 experiments/make_instances.sh
# Submit from the repo root:
#   sbatch experiments/engaging.sbatch                # 32 solves at a time
#   sbatch --export=ALL,JOBS=24 experiments/engaging.sbatch
# Watch: squeue -u $USER ; tail -f slurm-<jobid>.out
#
# mit_normal allows 12 h per job and 96 cores per user. 280 benchmark runs at 60 s CPU take ~10 min with
# 32 at a time; the six optimum solves (2 h limit each) and the E4 rerun take the rest. Resubmitting
# resumes: finished runs and solved optima are skipped.
#SBATCH -J agentic-bnb
#SBATCH -p mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=96G
#SBATCH -t 11:00:00
#SBATCH -o slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
JOBS="${JOBS:-32}"   # keep below --cpus-per-task: leaves cores for the harness processes and the OS
echo "job $SLURM_JOB_ID on $(hostname), $SLURM_CPUS_PER_TASK cpus, $JOBS solves at a time"
experiments/run_overnight.sh "$JOBS"
