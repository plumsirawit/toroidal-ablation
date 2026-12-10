#!/usr/bin/env bash
set -euo pipefail

root="${1:?Usage: scripts/run_attempt2.sh FROZEN_ROOT DEVICE ENGINE [--retry-failed]}"
device="${2:?Supply the frozen device}"
engine="${3:?Supply the frozen engine}"
retry=("${@:4}")
train_python="${ATTEMPT2_TRAIN_PYTHON:-python3}"
analysis_python="${ATTEMPT2_ANALYSIS_PYTHON:-$train_python}"
analysis_workers="${ATTEMPT2_ANALYSIS_WORKERS:-8}"

export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_CACHE_PATH="$root/cuda-cache" MPLCONFIGDIR="$root/matplotlib"
exec >>"$root/execution.log" 2>&1
printf '\nStarting Attempt 2 controller at %s\n' "$(date -Iseconds)"

for tranche in core remaining diagnostic; do
    "$train_python" -m toroidal.attempt2 train --root "$root" --device "$device" \
        --engine "$engine" --tranche "$tranche" "${retry[@]}"
done
"$train_python" -m toroidal.attempt2 evaluate --root "$root" --device "$device" \
    --engine "$engine" --tranche all --with-failures
"$analysis_python" -m toroidal.attempt2.analyze --root "$root" --output "$root/analysis" \
    --attempt1-root /tmp/toroidal-ablation-study
"$analysis_python" -m toroidal.attempt2.representation --root "$root" --output "$root/analysis" \
    --workers "$analysis_workers"
printf 'Finished Attempt 2 controller at %s\n' "$(date -Iseconds)"
