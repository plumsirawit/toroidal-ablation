#!/usr/bin/env bash
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES=
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 ONEDNN_MAX_CPU_ISA=AVX2
base="$PWD/outputs/phase2/a"
python="$base/cpu-env/bin/python"
status_dir="$base/logs"
mode="${1:?Specify gate0 or tranche}"

report() {
    local subject="$1" body="$2"
    printf '[Toroidal 2A] %s\n%s\n' "$subject" "$body"
    if [[ -x /usr/sbin/sendmail ]]; then
        {
            printf 'To: work@sirawit.space\nSubject: [Toroidal 2A] %s\n' "$subject"
            printf 'Content-Type: text/plain; charset=UTF-8\n\n%s\n' "$body"
        } | timeout 15 /usr/sbin/sendmail -t -oi || printf 'Euler mail dispatch failed\n' >&2
    else
        printf 'Euler sendmail is unavailable\n' >&2
    fi
}

on_exit() {
    local code="$?"
    if ((code)); then
        report "Slurm job $SLURM_JOB_ID stopped" "Stage $stage exited with code $code. Log: $status_dir/$mode-$SLURM_JOB_ID.log"
    fi
}
trap on_exit EXIT

stage=environment
[[ -x "$python" ]] || bash scripts/phase2a_env.sh
"$python" -c 'import torch; assert torch.__version__ == "2.7.1+cpu"'

case "$mode" in
    gate0)
        stage=correctness
        "$python" -m unittest discover -s tests -p test_phase2a.py -v 2>&1 | tee "$status_dir/correctness-$SLURM_JOB_ID.log"
        stage=pilot
        "$python" -m toroidal.phase2.a gate0 --hours-available "${2:-22}"
        stage=export
        destination="$PWD/results/phase2/a"
        mkdir -p "$destination"
        cp "$base/manifest.json" "$destination/manifest.json"
        cp "$base/pilot.json" "$destination/cpu_pilot.json"
        cp "$status_dir/correctness-$SLURM_JOB_ID.log" "$destination/correctness-$SLURM_JOB_ID.log"
        report "Gate 0 passed on Euler" "Slurm job $SLURM_JOB_ID passed correctness and the CPU feasibility pilot. The dependent job can start the 64-run validation-only tranche. Pilot results: $base/pilot.json"
        ;;
    tranche)
        stage=validation
        report "Validation tranche started" "Slurm job $SLURM_JOB_ID is running the frozen Phase 2A validation tranche. Log: $status_dir/tranche-$SLURM_JOB_ID.log"
        "$python" -m toroidal.phase2.a tranche
        report "Validation tranche complete" "Slurm job $SLURM_JOB_ID completed all 64 Phase 2A trajectories. The compact exports are in results/phase2/a. Test evaluation and the remaining 384 runs are held at the protocol approval gate."
        ;;
    *)
        printf 'Unknown job mode %s\n' "$mode" >&2
        exit 2
        ;;
esac
