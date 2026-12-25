#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH -t 3-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# nuPlan closed-loop simulation -> CLS. Submit with slurm/ed.sh:
#   bash slurm/ed.sh submit sim KIND=teacher SPLIT=val14
#   bash slurm/ed.sh submit sim CKPT=$EDGEDIFFUS_RUNS/qat_s2_seed0/best.pth SPLIT=test14-hard CHALLENGE=closed_loop_reactive_agents
# SPLIT: val14 | test14-hard | test14-random
# CHALLENGE: closed_loop_nonreactive_agents (default) | closed_loop_reactive_agents
source slurm/common.sh
KIND="${KIND:-student}"
SPLIT="${SPLIT:-val14}"
CHALLENGE="${CHALLENGE:-closed_loop_nonreactive_agents}"
if [ "$KIND" = "teacher" ]; then CKPT="$TEACHER_DIR/model.pth"; else CKPT="${CKPT:?set CKPT}"; fi
[ "$SPLIT" = "val14" ] && BUILDER=nuplan || BUILDER=nuplan_challenge
UID_="edgediffus/$SPLIT/$RUN"
# nuPlan writes to $NUPLAN_EXP_ROOT/exp/<experiment_name>/<job_name>/<experiment_uid>,
# with experiment_name=simulation and job_name=<challenge> (nuplan default_experiment.yaml).
OUT="$NUPLAN_EXP_ROOT/exp/simulation/$CHALLENGE/$UID_"
SIM="python \"$NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py\" \
    +simulation=$CHALLENGE \
    planner=edgediffus_planner \
    planner.edgediffus_planner.args_file=$TEACHER_DIR/args.json \
    planner.edgediffus_planner.ckpt_path=$CKPT \
    planner.edgediffus_planner.model_kind=$KIND \
    scenario_builder=$BUILDER scenario_filter=$SPLIT experiment_uid=$UID_ \
    verbose=true worker=ray_distributed worker.threads_per_node=$CPUS distributed_mode=SINGLE_NODE \
    number_of_gpus_allocated_per_simulation=0.1 enable_simulation_progress_bar=false \
    'hydra.searchpath=[pkg://edgediffus.nuplan_cfg, pkg://diffusion_planner.config.scenario_filter, pkg://diffusion_planner.config, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]'"
# A finished simulation (aggregated metrics on disk) is only summarised again, but only if it is
# newer than the checkpoint: after retraining, old scores move aside and the simulation runs again.
DONE_FILE=$(ls -t "$OUT"/aggregator_metric/*.parquet 2>/dev/null | head -1 || true)
if [ -n "$DONE_FILE" ] && [ "$DONE_FILE" -nt "$CKPT" ]; then
    echo "simulation already finished in $OUT; summarising only"
    SIM="true"
elif [ -n "$DONE_FILE" ]; then
    OLD="$OUT.superseded_$(date +%Y%m%d_%H%M%S)"
    echo "checkpoint is newer than the scores in $OUT: moving them to $OLD and simulating again"
    mv "$OUT" "$OLD"
fi
run_stage bash -c "$SIM && python scripts/summarize_nuplan.py \"$OUT\" && \
  cp \"$OUT/closed_loop_summary.json\" \"$RUN_DIR/\""
