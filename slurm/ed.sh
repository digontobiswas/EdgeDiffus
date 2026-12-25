#!/bin/bash
# EdgeDiffus job control for PARAM Shakti. Run on the LOGIN node, from the repo
# clone under /scratch/$USER (the cluster only accepts jobs submitted from /scratch).
#
#   bash slurm/ed.sh submit STAGE [KEY=VALUE ...]   submit one stage (1 GPU, 12 CPUs, 72 h)
#   bash slurm/ed.sh pipeline N_STEPS SEED          distill -> eval+ptq+mixed -> qat -> export, chained
#   bash slurm/ed.sh status                         queue + state/progress of every run
#   bash slurm/ed.sh stop RUN [--now]               pause: save and exit (next save point, or at once)
#   bash slurm/ed.sh resume RUN                     continue a paused / given-up run from its last save
#   bash slurm/ed.sh cancel RUN                     kill the job now (keeps the last autosave), no resubmit
#   bash slurm/ed.sh log RUN [LINES]                tail of the latest .out and .err
#   bash slurm/ed.sh watch [MINUTES] [--sync]       login-node loop: resubmit runs whose job vanished
#                                                   (and with --sync push results to GitHub)
# STAGE: smoke prep teacher distill eval ptq mixed qat sim export
# KEY=VALUE: N_STEPS SEED RUN EXTRA CPUS TIME CKPT SPLIT TOTAL KIND CHALLENGE QAT_BITS CHAIN
# Examples:
#   bash slurm/ed.sh submit distill N_STEPS=2 SEED=0
#   bash slurm/ed.sh submit distill N_STEPS=2 SEED=0 RUN=distill_s2_seed0_noot EXTRA="distill.lambda_ot=0"
#   bash slurm/ed.sh submit prep SPLIT=train TOTAL=200000
#   bash slurm/ed.sh submit sim CKPT=$EDGEDIFFUS_RUNS/qat_s2_seed0/best.pth SPLIT=val14
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source setup/env.sh
JOBS="$EDGEDIFFUS_WORK/jobs"
mkdir -p "$JOBS" logs
MAX_CRASHES="${MAX_CRASHES:-3}"
KEYS="STAGE N_STEPS SEED RUN EXTRA CPUS TIME CKPT SPLIT TOTAL KIND CHALLENGE QAT_BITS CHAIN MAX_CRASHES"

die() { echo "error: $*" >&2; exit 1; }

require_scratch() {
    case "$(pwd)" in
        /scratch/*|*/scratch/*) ;;
        *) die "PARAM Shakti requires jobs to be submitted from /scratch/\$USER; clone the repo there (now in $(pwd))" ;;
    esac
}

script_of() {
    case "$1" in
        smoke) echo slurm/00_smoke.slurm ;;     prep) echo slurm/01_preprocess.slurm ;;
        teacher) echo slurm/02_teacher_eval.slurm ;; distill) echo slurm/10_distill.slurm ;;
        eval) echo slurm/11_eval_student.slurm ;; ptq) echo slurm/20_ptq.slurm ;;
        mixed) echo slurm/30_mixed.slurm ;;     qat) echo slurm/40_qat.slurm ;;
        sim) echo slurm/50_closed_loop.slurm ;; export) echo slurm/60_export.slurm ;;
        *) die "unknown stage '$1' (smoke prep teacher distill eval ptq mixed qat sim export)" ;;
    esac
}

next_of() {   # what CHAIN=1 submits after a stage finishes
    case "$1" in
        distill) echo "eval ptq mixed" ;;
        mixed) echo "qat" ;;
        qat) echo "export" ;;
        *) echo "" ;;
    esac
}

ckpt_tag() {   # <run folder>_<file stem>, e.g. ptq_s2_seed0_w4a8 for .../ptq_s2_seed0/w4a8.pth
    local f="${1%/}" stem
    stem=$(basename "$f"); stem="${stem%.*}"
    echo "$(basename "$(dirname "$f")")_$stem"
}

default_run() {
    local s="s${N_STEPS}_seed${SEED}"
    case "$STAGE" in
        smoke) echo "smoke" ;;
        prep) echo "prep_${SPLIT:-mini}" ;;
        teacher) echo "teacher_eval" ;;
        eval) if [ -n "${CKPT:-}" ]; then echo "eval_$(ckpt_tag "$CKPT")"; else echo "student_eval_$s"; fi ;;
        sim) local ch=nr
             [ "${CHALLENGE:-closed_loop_nonreactive_agents}" = closed_loop_reactive_agents ] && ch=r
             if [ "${KIND:-student}" = teacher ]; then echo "sim_${SPLIT:-val14}_teacher_$ch"
             else echo "sim_${SPLIT:-val14}_$(ckpt_tag "$CKPT")_$ch"; fi ;;
        *) echo "${STAGE}_$s" ;;
    esac
}

active_job() {   # job id of a pending/running job for this run, if any
    squeue -h -u "$USER" -n "ed_$1" -o "%i" 2>/dev/null | head -1
}

save_env() {
    local f="$JOBS/$RUN.env"
    : > "$f"
    for k in $KEYS; do
        if [ -n "${!k:-}" ]; then printf 'export %s=%q\n' "$k" "${!k}" >> "$f"; fi
    done
}

do_sbatch() {   # do_sbatch RUN [BEGIN]
    local run="$1" begin="${2:-}"
    [ -f "$JOBS/$run.env" ] || die "no submission record for $run ($JOBS/$run.env)"
    # shellcheck disable=SC1090
    ( source "$JOBS/$run.env"
      args=(-J "ed_$run" --export=ALL,RUN="$run")
      [ -n "${CPUS:-}" ] && args+=(-c "$CPUS")
      [ -n "${TIME:-}" ] && args+=(-t "$TIME")
      [ -n "$begin" ] && args+=(--begin="$begin")
      jid=$(sbatch --parsable "${args[@]}" "$(script_of "$STAGE")")
      echo "$jid $(date '+%F %T') ${begin:-now}" >> "$JOBS/$run.jobs"
      echo "submitted $run ($STAGE) as job $jid${begin:+, starting $begin}" )
}

cmd_submit() {
    require_scratch
    STAGE="${1:?stage}"; shift
    script_of "$STAGE" >/dev/null
    for kv in "$@"; do
        [[ "$kv" == *=* ]] || die "expected KEY=VALUE, got '$kv'"
        k="${kv%%=*}"; [[ " $KEYS " == *" $k "* ]] || die "unknown key $k (allowed: $KEYS)"
        printf -v "$k" '%s' "${kv#*=}"; export "${k?}"
    done
    N_STEPS="${N_STEPS:-2}"; SEED="${SEED:-0}"
    if [ "$STAGE" = "qat" ] && [ -z "${QAT_BITS:-}" ]; then
        local alloc="$EDGEDIFFUS_RUNS/mixed_s${N_STEPS}_seed${SEED}/alloc_bops_w4a8_safety.json"
        if [ -f "$alloc" ]; then QAT_BITS="$alloc"; else QAT_BITS="uniform:4:8"; fi
    fi
    if [ "$STAGE" = sim ] && [ "${KIND:-student}" != teacher ] && [ -z "${CKPT:-}" ]; then
        die "sim needs CKPT=<checkpoint> (or KIND=teacher)"
    fi
    RUN="${RUN:-$(default_run)}"
    [ -n "$RUN" ] || die "could not build a run name; pass RUN="
    [ -z "$(active_job "$RUN")" ] || die "$RUN already has a queued/running job ($(active_job "$RUN"))"
    mkdir -p "$EDGEDIFFUS_RUNS/$RUN"
    rm -f "$EDGEDIFFUS_RUNS/$RUN/STOP" "$EDGEDIFFUS_RUNS/$RUN/.paused" "$EDGEDIFFUS_RUNS/$RUN/.done" \
          "$EDGEDIFFUS_RUNS/$RUN/.unhealthy"
    echo 0 > "$JOBS/$RUN.crashes"
    save_env
    do_sbatch "$RUN"
}

_state() {   # one-word state of a run
    local run="$1" rd="$EDGEDIFFUS_RUNS/$1" jid
    jid=$(active_job "$run")
    if [ -n "$jid" ]; then squeue -h -j "$jid" -o "%T" 2>/dev/null | head -1; return; fi
    if [ -f "$rd/.done" ]; then echo done; return; fi
    if [ -f "$rd/.unhealthy" ]; then echo unhealthy; return; fi
    if [ -f "$rd/STOP" ]; then echo paused; return; fi
    if [ "$(cat "$JOBS/$run.crashes" 2>/dev/null || echo 0)" -gt "$MAX_CRASHES" ]; then echo gave-up; return; fi
    echo no-job
}

cmd_status() {
    echo "== queue"
    squeue -u "$USER" -o "%.9i %.32j %.9T %.11M %.11l %.4C %.12b %R" 2>/dev/null || true
    echo
    printf '%-34s %-10s %-9s %-14s %s\n' RUN STAGE STATE PROGRESS LAST_JOB
    for f in "$JOBS"/*.env; do
        [ -e "$f" ] || continue
        local run stage prog last
        run=$(basename "$f" .env)
        stage=$(grep -o 'STAGE=[a-z]*' "$f" | cut -d= -f2)
        prog=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print('%s/%s' % (d['iter'], d['max_iters']))" \
               "$EDGEDIFFUS_RUNS/$run/status.json" 2>/dev/null || echo -)
        last=$(tail -1 "$JOBS/$run.jobs" 2>/dev/null | cut -d' ' -f1-3 || echo -)
        printf '%-34s %-10s %-9s %-14s %s\n' "$run" "$stage" "$(_state "$run")" "$prog" "$last"
    done
}

cmd_stop() {
    local run="${1:?run}" now="${2:-}"
    [ -f "$JOBS/$run.env" ] || die "unknown run $run (see: bash slurm/ed.sh status)"
    [ -f "$EDGEDIFFUS_RUNS/$run/.done" ] && { echo "$run is already finished"; return; }
    touch "$EDGEDIFFUS_RUNS/$run/STOP"
    local jid; jid=$(active_job "$run")
    if [ -z "$jid" ]; then echo "$run has no active job; marked as paused"; return; fi
    if [ "$now" = "--now" ]; then
        scancel -b -s USR1 "$jid" && echo "$run (job $jid): saving and stopping now"
    else
        echo "$run (job $jid): will save and stop within a few seconds of the next iteration"
        echo "(stages without a training loop stop only with --now or cancel)"
    fi
}

cmd_resume() {
    require_scratch
    local run="${1:?run}"
    [ -f "$JOBS/$run.env" ] || die "unknown run $run (see: bash slurm/ed.sh status)"
    [ -z "$(active_job "$run")" ] || die "$run is already queued/running"
    if [ -f "$EDGEDIFFUS_RUNS/$run/.unhealthy" ]; then
        echo "$run failed a health check; resuming from its last healthy checkpoint:"
        cat "$EDGEDIFFUS_RUNS/$run/health_fail.json" 2>/dev/null || true
    fi
    rm -f "$EDGEDIFFUS_RUNS/$run/STOP" "$EDGEDIFFUS_RUNS/$run/.paused" "$EDGEDIFFUS_RUNS/$run/.done" \
          "$EDGEDIFFUS_RUNS/$run/.unhealthy"
    echo 0 > "$JOBS/$run.crashes"
    do_sbatch "$run"
}

cmd_cancel() {
    local run="${1:?run}" jid
    touch "$EDGEDIFFUS_RUNS/$run/STOP"
    jid=$(active_job "$run")
    if [ -n "$jid" ]; then scancel "$jid"; echo "cancelled job $jid; $run stays paused (resume continues from its last save)"; fi
}

cmd_log() {
    local run="${1:?run}" n="${2:-60}" jid
    jid=$(tail -1 "$JOBS/$run.jobs" 2>/dev/null | cut -d' ' -f1)
    [ -n "$jid" ] || die "no jobs recorded for $run"
    for ext in out err; do
        for f in logs/ed_"${run}"_"${jid}"*."$ext"; do
            [ -e "$f" ] || continue
            echo "===== $f"; tail -n "$n" "$f"
        done
    done
}

cmd_watch() {
    require_scratch
    local minutes="${1:-30}" sync="${2:-}"
    [ "$minutes" = "--sync" ] && { sync="--sync"; minutes=30; }
    echo "watching every $minutes min on $(hostname) (stop with Ctrl-C or kill $$)"
    while true; do
        for f in "$JOBS"/*.env; do
            [ -e "$f" ] || continue
            local run; run=$(basename "$f" .env)
            if [ "$(_state "$run")" = "no-job" ]; then
                echo "$(date '+%F %T') $run has no job and is not done/paused: resubmitting"
                do_sbatch "$run" || true
            fi
        done
        if [ "$sync" = "--sync" ]; then bash scripts/sync_results.sh || echo "result sync failed (will retry)"; fi
        sleep $(( minutes * 60 ))
    done
}

cmd_pipeline() {
    local n="${1:-2}" s="${2:-0}"
    cmd_submit distill N_STEPS="$n" SEED="$s" CHAIN=1
    echo "chained: distill -> (eval, ptq, mixed) -> qat (bits from mixed) -> export"
}

cmd_chain() {   # called by a finished job: submit its next stages
    local run="$1"
    # shellcheck disable=SC1090
    source "$JOBS/$run.env"
    local st="$STAGE" n="${N_STEPS:-2}" s="${SEED:-0}" next
    for next in $(next_of "$st"); do
        ( unset RUN EXTRA CKPT QAT_BITS TIME; cmd_submit "$next" N_STEPS="$n" SEED="$s" CHAIN=1 ) || true
    done
}

case "${1:-}" in
    submit) shift; cmd_submit "$@" ;;
    pipeline) shift; cmd_pipeline "$@" ;;
    status) cmd_status ;;
    stop) shift; cmd_stop "$@" ;;
    resume) shift; cmd_resume "$@" ;;
    cancel) shift; cmd_cancel "$@" ;;
    log) shift; cmd_log "$@" ;;
    watch) shift; cmd_watch "$@" ;;
    _resubmit) shift; do_sbatch "$@" ;;
    _chain) shift; cmd_chain "$@" ;;
    *) sed -n '2,22p' "$0"; exit 1 ;;
esac
