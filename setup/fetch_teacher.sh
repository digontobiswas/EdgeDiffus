#!/bin/bash
# Download the released Diffusion Planner checkpoint (teacher f) if it is not
# already in $TEACHER_DIR. Login node only.   bash setup/fetch_teacher.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

BASE="https://huggingface.co/ZhengYinan2001/Diffusion-Planner/resolve/main"
mkdir -p "$TEACHER_DIR"
for f in args.json model.pth; do
    if [ -s "$TEACHER_DIR/$f" ]; then
        echo "present: $TEACHER_DIR/$f"
    else
        echo "downloading $f"
        wget -c --progress=dot:giga -O "$TEACHER_DIR/$f.part" "$BASE/$f"
        mv "$TEACHER_DIR/$f.part" "$TEACHER_DIR/$f"
    fi
done
sha256sum "$TEACHER_DIR"/args.json "$TEACHER_DIR"/model.pth | tee "$TEACHER_DIR/SHA256SUMS"
