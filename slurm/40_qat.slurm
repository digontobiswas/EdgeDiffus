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
#   bash slurm/ed.sh submit qat N_STEPS=2 SEED=0            (bits from the mixed run if present)
#   bash slurm/ed.sh submit qat N_STEPS=2 SEED=0 RUN=qat_s2_seed0_nodagger EXTRA="qat.dagger=false"
# C3 closed-loop QAT. Autosaves; resumes after walltime or crash.
source slurm/common.sh
export QAT_BITS="${QAT_BITS:-uniform:4:8}"
# shellcheck disable=SC2086
run_stage python scripts/train_qat.py --config configs/qat.yaml --run-name "$RUN" --set seed="$SEED" ${EXTRA:-}
