#!/bin/bash
# One-time environment setup. Run on a PARAM Shakti LOGIN node (compute nodes
# have no internet):   bash setup/install_env.sh
#
# Why uv: the cluster's module Python has no working SSL, so pip cannot reach
# PyPI. uv downloads its own Python 3.9 (with SSL) and builds a plain venv.
# Idempotent: re-running skips whatever is already there.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-900}"   # large wheels (torch 2.2 GB) on a slow link

echo "== EdgeDiffus environment setup =="
echo "venv:  $VENV_DIR"
echo "deps:  $DEPS_DIR"

# 1. uv (single static binary in ~/.local/bin)
if ! command -v uv >/dev/null 2>&1; then
    echo "-- installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

# 2. Python 3.9 venv (nuplan-devkit and the teacher were built for 3.9)
if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "-- creating venv"
    uv python install 3.9
    uv venv --python 3.9 --seed "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
PY="$VENV_DIR/bin/python"
"$PY" -c "import ssl, sys; print('python', sys.version.split()[0], '| ssl ok')"

# 3. Third-party code: cloned, never copied into this repository
mkdir -p "$DEPS_DIR"
if [ ! -d "$NUPLAN_DEVKIT_ROOT/.git" ]; then
    git clone https://github.com/motional/nuplan-devkit.git "$NUPLAN_DEVKIT_ROOT"
fi
if [ ! -d "$DIFFUSION_PLANNER_ROOT/.git" ]; then
    git clone https://github.com/ZhengYinan-AIR/Diffusion-Planner.git "$DIFFUSION_PLANNER_ROOT"
fi
echo "nuplan-devkit     $(cd "$NUPLAN_DEVKIT_ROOT" && git rev-parse --short HEAD)"
echo "Diffusion-Planner $(cd "$DIFFUSION_PLANNER_ROOT" && git rev-parse --short HEAD)"

# 4. PyTorch 2.0.0 + CUDA 11.8 (the teacher's pin; runs on V100 = sm_70)
uv pip install --python "$PY" torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118

# Every later install is constrained to this torch, so nothing can silently
# upgrade it (timm, for example, pulls the newest torchvision otherwise).
printf "torch==2.0.0\ntorchvision==0.15.1\n" > "$DEPS_DIR/constraints.txt"
# PARAM Shakti runs CentOS 7 (glibc 2.17, gcc 4.8.5), which cannot compile modern
# pandas/numpy/scipy/... from source. These packages must come as prebuilt wheels;
# the resolver then picks the newest version that ships one for this system.
ONLY_BINARY="numpy,pandas,scipy,shapely,rasterio,pyogrio,opencv-python,rtree,pyproj,fiona,matplotlib,scikit-learn,pyarrow,grpcio,psutil,aiohttp,yarl,multidict,frozenlist,pillow,lxml,ray,pyzmq,cryptography,orjson,msgpack,kiwisolver,contourpy,onnx,onnxruntime,tensorboard,protobuf,opencv-python-headless,regex,tokenizers,safetensors"
C=(--constraint "$DEPS_DIR/constraints.txt" --only-binary "$ONLY_BINARY")

# 5. nuplan-devkit requirements, minus notebook / dev-only tools.
#    hydra-core 1.1.0rc1 depends on omegaconf 2.1.0rc1, whose metadata current
#    installers reject ("PyYAML>=5.1.*"); the 1.1.0 release (omegaconf 2.1.x) is used
#    instead. The nuPlan simulation config composes with it unchanged (tested).
grep -v -E '^(jupyter|jupyterlab|pre-commit|testbook)\b' "$NUPLAN_DEVKIT_ROOT/requirements.txt" \
    | sed -e 's/^hydra-core==1\.1\.0rc1/hydra-core==1.1.0/' > "$DEPS_DIR/nuplan_requirements.txt"
uv pip install --python "$PY" "${C[@]}" -r "$DEPS_DIR/nuplan_requirements.txt"
uv pip install --python "$PY" --no-deps -e "$NUPLAN_DEVKIT_ROOT"

# 6. teacher requirements (same pins as Diffusion-Planner/requirements_torch.txt) and the teacher package
uv pip install --python "$PY" "${C[@]}" pytorch_lightning==2.0.1 tensorboard==2.11.2 timm==1.0.10 mmengine
uv pip install --python "$PY" --no-deps -e "$DIFFUSION_PLANNER_ROOT"

# 7. this project
uv pip install --python "$PY" "${C[@]}" -r "$EDGEDIFFUS_HOME/requirements.txt"
uv pip install --python "$PY" --no-deps -e "$EDGEDIFFUS_HOME"

# 8. import check (CPU only here; GPU is checked by slurm/00_smoke.slurm)
"$PY" - <<'EOF'
import torch, nuplan, diffusion_planner, edgediffus, timm, onnx
from diffusion_planner.model.diffusion_planner import Diffusion_Planner
assert torch.__version__.startswith("2.0.0"), torch.__version__
print("torch", torch.__version__, "| cuda build", torch.version.cuda)
print("imports ok: nuplan, diffusion_planner, edgediffus")
EOF
echo "== done. Next: bash setup/fetch_teacher.sh ; python3 scripts/check_data.py =="
