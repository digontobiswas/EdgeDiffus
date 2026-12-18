#!/bin/bash
# Source this file in every shell and job:   source setup/env.sh
# Every path can be overridden before sourcing, or in setup/env.local.sh
# (not tracked by git) for per-user or laptop settings.

EDGEDIFFUS_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EDGEDIFFUS_HOME

if [ -f "$EDGEDIFFUS_HOME/setup/env.local.sh" ]; then
    # shellcheck disable=SC1091
    source "$EDGEDIFFUS_HOME/setup/env.local.sh"
fi

# ---- work area on scratch ($SCRATCH on PARAM Shakti, e.g. /scratch/scratch26/<user>;
#      2 TB soft quota, files untouched for 60 days are purged)
export EDGEDIFFUS_WORK="${EDGEDIFFUS_WORK:-${SCRATCH:-/scratch/$USER}/edgediffus_work}"
export EDGEDIFFUS_CACHE="${EDGEDIFFUS_CACHE:-$EDGEDIFFUS_WORK/cache}"
export EDGEDIFFUS_RUNS="${EDGEDIFFUS_RUNS:-$EDGEDIFFUS_WORK/runs}"
export TEACHER_DIR="${TEACHER_DIR:-$EDGEDIFFUS_WORK/teacher}"
export DEPS_DIR="${DEPS_DIR:-$EDGEDIFFUS_WORK/deps}"
export NUPLAN_DEVKIT_ROOT="${NUPLAN_DEVKIT_ROOT:-$DEPS_DIR/nuplan-devkit}"
export DIFFUSION_PLANNER_ROOT="${DIFFUSION_PLANNER_ROOT:-$DEPS_DIR/Diffusion-Planner}"

# ---- nuPlan. If someone already has the dataset on the cluster, point
# NUPLAN_DATA_ROOT / NUPLAN_MAPS_ROOT at it in env.local.sh, or list extra
# places to look in NUPLAN_SEARCH_PATHS (colon separated).
export NUPLAN_DATA_ROOT="${NUPLAN_DATA_ROOT:-${SCRATCH:-/scratch/$USER}/nuplan/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}"
export NUPLAN_EXP_ROOT="${NUPLAN_EXP_ROOT:-$EDGEDIFFUS_WORK/nuplan_exp}"
export NUPLAN_SEARCH_PATHS="${NUPLAN_SEARCH_PATHS:-}"
# Archives this project needs (train cities can be added later).
export NUPLAN_WANT="${NUPLAN_WANT:-nuplan-v1.1_mini.zip,nuplan-v1.1_val.zip,nuplan-v1.1_test.zip,nuplan-v1.1_train_boston.zip,nuplan-v1.1_train_pittsburgh.zip,nuplan-v1.1_train_singapore.zip}"

# ---- python environment (in $HOME: backed up, not purged)
export VENV_DIR="${VENV_DIR:-$HOME/venvs/edgediffus}"
export PATH="$HOME/.local/bin:$PATH"
if [ -f "$VENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$EDGEDIFFUS_WORK" "$EDGEDIFFUS_CACHE" "$EDGEDIFFUS_RUNS" "$TEACHER_DIR" "$DEPS_DIR" "$NUPLAN_EXP_ROOT" 2>/dev/null || true
