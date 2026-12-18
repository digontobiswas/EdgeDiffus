#!/bin/bash
#SBATCH -p shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH -t 3-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# CPU-only feature extraction (shared partition, no GPU). Submit with slurm/ed.sh:
#   bash slurm/ed.sh submit prep SPLIT=mini TOTAL=5000
#   bash slurm/ed.sh submit prep SPLIT=val14
#   bash slurm/ed.sh submit prep SPLIT=test14-hard
#   bash slurm/ed.sh submit prep SPLIT=train TOTAL=200000
# Existing .npz files are skipped, so a resubmitted job continues where it stopped.
source slurm/common.sh
ARGS=(--split "${SPLIT:?set SPLIT}" --workers "$CPUS")
[ -n "${TOTAL:-}" ] && ARGS+=(--total "$TOTAL")
run_stage python scripts/preprocess.py "${ARGS[@]}"
