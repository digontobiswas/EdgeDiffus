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
#   bash slurm/ed.sh submit distill N_STEPS=2 SEED=0
#   bash slurm/ed.sh submit distill N_STEPS=2 SEED=0 RUN=distill_s2_seed0_noot EXTRA="distill.lambda_ot=0"
# C1 few-step distillation. Autosaves; resumes after walltime or crash.
source slurm/common.sh
# shellcheck disable=SC2086
run_stage python scripts/train_distill.py --config configs/distill.yaml --run-name "$RUN" \
    --set seed="$SEED" student.n_steps="$N_STEPS" ${EXTRA:-}
