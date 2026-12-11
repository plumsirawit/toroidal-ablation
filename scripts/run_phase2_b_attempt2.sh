#!/usr/bin/env bash
set -euo pipefail
root="${1:?Usage: scripts/run_phase2_b_attempt2.sh FROZEN_ROOT DEVICE}"
device="${2:?Supply the frozen device}"
trainer="${PHASE2B2_TRAIN_PYTHON:-python3}"
analyst="${PHASE2B2_ANALYSIS_PYTHON:-$trainer}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_CACHE_PATH="$root/cuda-cache" MPLCONFIGDIR="$root/matplotlib"
exec >>"$root/execution.log" 2>&1
monitor_pid=
cpu_monitor_pid=
if [[ "$device" == cuda ]]; then
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.free \
      --format=csv --loop=15 >>"$root/gpu-resource.csv" 2>&1 &
    monitor_pid=$!
fi
if command -v vmstat >/dev/null; then
    vmstat -n 15 >>"$root/cpu-resource.log" 2>&1 &
    cpu_monitor_pid=$!
fi
cleanup() {
    if [[ -n "$monitor_pid" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
    fi
    if [[ -n "$cpu_monitor_pid" ]]; then
        kill "$cpu_monitor_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
printf 'Branch B Attempt 2 controller started %s\n' "$(date -Iseconds)"
"$trainer" -m toroidal.phase2.b.attempt2 train --root "$root" --device "$device"
"$trainer" -m toroidal.phase2.b.attempt2 evaluate --root "$root" --device "$device"
"$analyst" -m toroidal.phase2.b.attempt2.analyze --root "$root" --repository "$PWD"
printf 'Branch B Attempt 2 controller complete %s\n' "$(date -Iseconds)"
