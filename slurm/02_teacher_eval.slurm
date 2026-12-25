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
#   bash slurm/ed.sh submit teacher
# Teacher (10 solver steps) and the fewer-solver-steps baselines, Val14 + Test14-hard,
# plus the logged human driving as a safety-metric reference. A teacher at N solver
# steps makes N+1 network calls, so the fair baseline for a 2-call student is
# --teacher-steps 1; every result file records network_calls.
source slurm/common.sh
run_stage bash -c 'for split in val test; do
    python scripts/eval_openloop.py --config configs/base.yaml --run-name "$RUN" --model gt --split $split || exit 1
    for steps in 10 4 2 1; do
        python scripts/eval_openloop.py --config configs/base.yaml --run-name "$RUN" --model teacher --teacher-steps $steps --split $split || exit 1
    done
done'
