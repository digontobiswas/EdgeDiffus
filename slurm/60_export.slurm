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
#   bash slurm/ed.sh submit export N_STEPS=2 SEED=0          (defaults to the QAT student)
# ONNX export (checked with onnxruntime) + V100 latency proxy, idle and under load.
source slurm/common.sh
CKPT="${CKPT:-$EDGEDIFFUS_RUNS/qat_s${N_STEPS}_seed${SEED}/best.pth}"
C="--config configs/export.yaml --run-name $RUN"
run_stage bash -c "python scripts/export_onnx.py $C --set student_ckpt=$CKPT && \
  python scripts/profile_latency.py $C --set student_ckpt=$CKPT && \
  python scripts/profile_latency.py $C --set student_ckpt=$CKPT profile.concurrent_load=true --model $CKPT && \
  python scripts/profile_latency.py $C --model teacher"
