#!/usr/bin/env bash
set -euo pipefail

root="${1:?Usage: bash scripts/run_study.sh OUTPUT_DIRECTORY [WORKERS] [DEVICE]}"
workers="${2:-1}"
device="${3:-auto}"
python_bin="${TOROIDAL_PYTHON:-python3}"

for sweep in main extension; do
    "$python_bin" -m toroidal.run train --config "configs/$sweep.json" \
        --output "$root/$sweep" --device "$device" --workers "$workers"
    "$python_bin" -m toroidal.run evaluate --config "configs/$sweep.json" \
        --output "$root/$sweep" --device "$device"
done
