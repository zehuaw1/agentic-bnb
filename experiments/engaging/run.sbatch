#!/bin/bash
# The long runs for the final report (experiments/run_overnight.sh) as one job on one Engaging node, so every
# arm runs on the same CPU. Submitted by remote.sh; do not sbatch it by hand unless the conda env exists.
#SBATCH -J agentic-bnb
#SBATCH -p mit_normal
#SBATCH --account=mit_general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=96G
#SBATCH -t 11:00:00
#SBATCH -o logs/overnight-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge
source activate agentic-bnb
set -u
JOBS="${JOBS:-32}"   # below --cpus-per-task: leaves cores for the harness processes and the OS
echo "job $SLURM_JOB_ID on $(hostname), $SLURM_CPUS_PER_TASK cpus, $JOBS solves at a time, $(date)"
PYTHON=python experiments/run_overnight.sh "$JOBS"
