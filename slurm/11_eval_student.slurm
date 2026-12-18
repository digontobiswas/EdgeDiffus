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
#   bash slurm/ed.sh submit eval N_STEPS=2 SEED=0            (defaults to the distilled student)
#   bash slurm/ed.sh submit eval RUN=eval_qat_s2 CKPT=$EDGEDIFFUS_RUNS/qat_s2_seed0/best.pth
# Open-loop metrics on Val14 and Test14-hard, with teacher-student Sinkhorn.
source slurm/common.sh
CKPT="${CKPT:-$EDGEDIFFUS_RUNS/distill_s${N_STEPS}_seed${SEED}/best.pth}"
run_stage bash -c "python scripts/eval_openloop.py --config configs/base.yaml --run-name $RUN --model $CKPT --split val --ref-teacher && \
                   python scripts/eval_openloop.py --config configs/base.yaml --run-name $RUN --model $CKPT --split test --ref-teacher"
