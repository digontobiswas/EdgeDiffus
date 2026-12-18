#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH -t 3-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# Submit with slurm/ed.sh (it sets the job name, RUN and the variables below), e.g.
#   bash slurm/ed.sh submit ptq N_STEPS=2 SEED=0
# PTQ sweep {W8A8, W4A8, W4A4} x {naive, smoothquant, svdquant}; finished settings are skipped on restart.
source slurm/common.sh
# shellcheck disable=SC2086
run_stage python scripts/run_ptq.py --config configs/ptq.yaml --run-name "$RUN" --set seed="$SEED" ${EXTRA:-}
