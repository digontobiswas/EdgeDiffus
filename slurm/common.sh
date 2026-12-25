#!/bin/bash
# Sourced by every job script. Provides `run_stage <command...>`, which runs the
# command under srun and then decides what happens next:
#
#   STOP file in the run dir        -> paused (you ran `ed.sh stop`/`cancel`, or a raw scancel)
#   walltime warning (USR1, 15 min) -> resubmit at once (state is saved first)
#   exit code 0                     -> done; with CHAIN=1 the next stages are submitted
#   crash (exit code != 0)          -> resubmit after 10 min, at most MAX_CRASHES times
#                                      in a row without progress, then give up
# Node failures are handled by `#SBATCH --requeue`; anything else that kills a
# job outright is picked up by `ed.sh watch` on the login node.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}"
source setup/env.sh
mkdir -p logs

RUN="${RUN:?RUN is not set: submit through slurm/ed.sh}"
JOBS="$EDGEDIFFUS_WORK/jobs"
[ -f "$JOBS/$RUN.env" ] && source "$JOBS/$RUN.env"
RUN_DIR="$EDGEDIFFUS_RUNS/$RUN"
mkdir -p "$RUN_DIR" "$JOBS"
MAX_CRASHES="${MAX_CRASHES:-3}"
CPUS="${SLURM_CPUS_PER_TASK:-4}"
export DATA_WORKERS="$(( CPUS > 4 ? CPUS - 2 : 2 ))"
export OMP_NUM_THREADS=2

echo "== job ${SLURM_JOB_ID:-local} | run $RUN | stage ${STAGE:-?} | $(hostname) | $(date)"
echo "   repo $(pwd) @ $(git rev-parse --short HEAD 2>/dev/null || echo '?') | cpus $CPUS | loader workers $DATA_WORKERS"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

_child=""
_on_walltime() {
    echo "== walltime warning: asking the run to save and stop"
    touch "$JOBS/$RUN.walltime"
    [ -n "$_child" ] && kill -USR1 "$_child" 2>/dev/null || true
}
_on_term() {
    # scancel (or anything else that sends TERM) = pause; never auto-resubmitted
    echo "== TERM received (scancel?): treating as a pause"
    touch "$RUN_DIR/STOP"
}
trap _on_walltime USR1
trap _on_term TERM

_iter_now() {
    python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('iter', -1))" \
        "$RUN_DIR/status.json" 2>/dev/null || echo -1
}

run_stage() {
    rm -f "$JOBS/$RUN.walltime" "$RUN_DIR/.done"
    set +e
    srun --ntasks=1 --cpus-per-task="$CPUS" "$@" &
    _child=$!
    wait "$_child"; rc=$?
    while kill -0 "$_child" 2>/dev/null; do wait "$_child"; rc=$?; done   # wait returns early on a trap
    set -e
    _after "$rc"
}

_after() {
    local rc="$1"
    _paused() {
        touch "$RUN_DIR/.paused"
        echo "== $RUN paused. Continue with: bash slurm/ed.sh resume $RUN"
        exit 0
    }
    # 0. health check failed: never resubmit a broken run
    if [ -f "$RUN_DIR/.unhealthy" ]; then
        echo "== $RUN stopped: health check failed. Reasons in $RUN_DIR/health_fail.json"
        echo "   the last healthy checkpoint is kept; after a fix: bash slurm/ed.sh resume $RUN"
        exit 0
    fi
    # 1. the training loop itself saw the STOP file
    [ -f "$RUN_DIR/.paused" ] && _paused
    # 2. stopped by a signal: walltime warning, or `ed.sh stop --now` (STOP file present)
    if [ -f "$JOBS/$RUN.walltime" ] || [ -f "$RUN_DIR/.resume_needed" ]; then
        rm -f "$JOBS/$RUN.walltime"
        [ -f "$RUN_DIR/STOP" ] && _paused
        echo 0 > "$JOBS/$RUN.crashes"
        echo "== walltime reached: resubmitting $RUN (continues from the last save)"
        bash slurm/ed.sh _resubmit "$RUN" || echo "!! resubmission failed: run 'bash slurm/ed.sh resume $RUN' on the login node"
        exit 0
    fi
    # 3. finished normally (a STOP that arrived too late does not matter)
    if [ "$rc" -eq 0 ]; then
        rm -f "$RUN_DIR/STOP"
        touch "$RUN_DIR/.done"
        echo 0 > "$JOBS/$RUN.crashes"
        echo "== $RUN finished"
        if [ "${CHAIN:-0}" = "1" ]; then
            bash slurm/ed.sh _chain "$RUN" || echo "!! could not submit the next stages: run them with slurm/ed.sh"
        fi
        exit 0
    fi
    # 4. killed on purpose (scancel / ed.sh cancel)
    [ -f "$RUN_DIR/STOP" ] && _paused
    # 5. crash
    local n last now
    n=$(cat "$JOBS/$RUN.crashes" 2>/dev/null || echo 0)
    last=$(cat "$JOBS/$RUN.lastiter" 2>/dev/null || echo -1)
    now=$(_iter_now)
    if [ "$now" -gt "$last" ]; then n=0; fi          # it made progress: start counting again
    n=$((n + 1))
    echo "$n" > "$JOBS/$RUN.crashes"
    echo "$now" > "$JOBS/$RUN.lastiter"
    if [ "$n" -le "$MAX_CRASHES" ]; then
        echo "== crash (exit $rc), attempt $n/$MAX_CRASHES without progress: resubmitting in 10 min"
        bash slurm/ed.sh _resubmit "$RUN" "now+10minutes" || echo "!! resubmission failed"
    else
        echo "== crash (exit $rc) $n times without progress: giving up. Read logs/ed_${RUN}_*.err,"
        echo "   fix, push, git pull here, then: bash slurm/ed.sh resume $RUN"
    fi
    exit "$rc"
}
