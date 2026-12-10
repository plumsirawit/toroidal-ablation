#!/usr/bin/env bash
set -euo pipefail

root="${1:?Usage: scripts/run_attempt3.sh FROZEN_ROOT DEVICE [--retry-failed]}"
device="${2:?Supply the frozen device}"
retry=("${@:3}")
trainer="${ATTEMPT3_TRAIN_PYTHON:-python3}"
analysis="${ATTEMPT3_ANALYSIS_PYTHON:-$trainer}"
workers="${ATTEMPT3_ANALYSIS_WORKERS:-8}"

export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_CACHE_PATH="$root/cuda-cache" MPLCONFIGDIR="$root/matplotlib"
exec >>"$root/execution.log" 2>&1
printf 'Attempt 3 controller started at %s\n' "$(date -Iseconds)"
"$trainer" -m toroidal.attempt3 train --root "$root" --device "$device" "${retry[@]}"
"$trainer" -m toroidal.attempt3 evaluate --root "$root" --device "$device"
"$analysis" -m toroidal.attempt3.analyze --root "$root"
"$analysis" -m toroidal.attempt3.representation --root "$root" --workers "$workers"
"$trainer" -m toroidal.attempt3.intervention --root "$root" --device "$device" \
    --attempt2 /var/tmp/toroidal-ablation-attempt2-spongn
"$analysis" -m toroidal.attempt3.report --root "$root" --repository "$PWD"
printf 'Attempt 3 controller completed at %s\n' "$(date -Iseconds)"
