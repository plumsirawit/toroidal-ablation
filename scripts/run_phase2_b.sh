#!/usr/bin/env bash
set -euo pipefail
root="${1:?Usage: scripts/run_phase2_b.sh FROZEN_ROOT DEVICE}"
device="${2:?Supply the frozen device}"
trainer="${PHASE2B_TRAIN_PYTHON:-python3}"
analyst="${PHASE2B_ANALYSIS_PYTHON:-$trainer}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_CACHE_PATH="$root/cuda-cache" MPLCONFIGDIR="$root/matplotlib"
exec >>"$root/execution.log" 2>&1
date -Iseconds
"$trainer" -m toroidal.phase2.b train --root "$root" --device "$device"
"$trainer" -m toroidal.phase2.b diagnostic --root "$root" --device "$device"
"$trainer" -m toroidal.phase2.b evaluate --root "$root" --device "$device"
"$analyst" -m toroidal.phase2.b.analyze --root "$root" --repository "$PWD"
printf 'Branch B controller completed at %s\n' "$(date -Iseconds)"
