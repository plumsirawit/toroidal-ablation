#!/usr/bin/env bash
set -euo pipefail

root="${1:?Usage: scripts/finalize_attempt2.sh FROZEN_ROOT TRAINING_UNIT}"
training_unit="${2:?Supply the training service name}"
analysis_python="${ATTEMPT2_ANALYSIS_PYTHON:-python3}"

export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec >>"$root/finalization.log" 2>&1
while systemctl --user is-active --quiet "$training_unit"; do
    sleep 30
done
if ! tail -n 1 "$root/execution.log" | grep -q '^Finished Attempt 2 controller'; then
    printf 'Training or analysis service ended before the final completion marker. See %s/execution.log\n' "$root"
    exit 1
fi
"$analysis_python" -m toroidal.attempt2.report --root "$root" --repository "$PWD"
