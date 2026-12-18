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
#   bash slurm/ed.sh submit smoke
# GPU + environment check, unit tests, then every stage on a tiny random teacher.
source slurm/common.sh
python -c "import torch; assert torch.cuda.is_available(), \"no GPU visible\"; print(torch.cuda.get_device_name(0))"
run_stage bash -c "python -m pytest -q tests && SMOKE_DEVICE=cuda SMOKE_DIR=$RUN_DIR/smoke bash scripts/smoke_pipeline.sh"
