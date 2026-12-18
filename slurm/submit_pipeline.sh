#!/bin/bash
# Kept for convenience: same as `bash slurm/ed.sh pipeline N_STEPS SEED`.
exec bash "$(dirname "${BASH_SOURCE[0]}")/ed.sh" pipeline "${1:-2}" "${2:-0}"
