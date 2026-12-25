#!/bin/bash
# Every stage, end to end, on a tiny random teacher and synthetic scenes.
# Minutes on a CPU; checks plumbing only (the numbers mean nothing).
#   bash scripts/smoke_pipeline.sh                 # CPU, temp folder
#   SMOKE_DEVICE=cuda bash scripts/smoke_pipeline.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export SMOKE_DIR="${SMOKE_DIR:-$(mktemp -d -t edgediffus_smoke_XXXX)}"
export SMOKE_DEVICE="${SMOKE_DEVICE:-cpu}"
C=configs/smoke.yaml
R="$SMOKE_DIR/runs"
echo "smoke dir: $SMOKE_DIR (device $SMOKE_DEVICE)"

python scripts/make_smoke_data.py
python scripts/eval_openloop.py --config $C --run-name eval --model teacher --split val
python scripts/eval_openloop.py --config $C --run-name eval --model teacher --teacher-steps 2 --split val
python scripts/eval_openloop.py --config $C --run-name eval --model gt --split val
python scripts/train_distill.py --config $C --run-name distill
CK="$R/distill/best.pth"
python scripts/eval_openloop.py --config $C --run-name eval --model "$CK" --split val --ref-teacher
python scripts/run_ptq.py --config $C --run-name ptq --set student_ckpt="$CK"
python scripts/eval_openloop.py --config $C --run-name eval --model "$R/ptq/teacher_w8a8_naive.pth" --split val
python scripts/run_mixed.py --config $C --run-name mixed --set student_ckpt="$CK"
python scripts/train_qat.py --config $C --run-name qat --set student_ckpt="$CK" bits="$R/mixed/alloc_bops_w4a8_safety.json"
python scripts/eval_openloop.py --config $C --run-name eval --model "$R/qat/best.pth" --split val --ref-teacher
python scripts/export_onnx.py --config $C --run-name export --set student_ckpt="$R/qat/best.pth"
python scripts/profile_latency.py --config $C --run-name export --set student_ckpt="$R/qat/best.pth"
echo "SMOKE PIPELINE OK ($SMOKE_DIR)"
