#!/usr/bin/env bash
# Run the complete D0 synthetic gate: manifest, oracle sampling per geometry and the nine
# learned score models, in parallel on one device. Usage: run_phase2_d0.sh ROOT [DEVICE]
set -euo pipefail
root=${1:?output root}
device=${2:-cuda}
python=${TOROIDAL_PYTHON:-python}
mkdir -p "$root/logs"
"$python" -m toroidal.phase2.d d0-manifest --root "$root" --device "$device"
pids=()
for geometry in R3 T3 Q3; do
  "$python" -m toroidal.phase2.d d0-oracle --root "$root" --geometry "$geometry" --device "$device" \
    > "$root/logs/oracle-$geometry.log" 2>&1 & pids+=($!)
  for seed in 0 1 2; do
    "$python" -m toroidal.phase2.d d0-train --root "$root" --geometry "$geometry" --seed "$seed" --device "$device" \
      > "$root/logs/train-$geometry-s$seed.log" 2>&1 & pids+=($!)
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
