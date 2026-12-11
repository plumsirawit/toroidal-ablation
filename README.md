# Toroidal latent representation ablation

This study tests whether allocating some of a fixed 32-dimensional latent
state to periodic coordinates improves held-out cross-entropy on modular and
ordinary addition. The [research note](notes/mixed_toroidal_latent_representation.pdf)
states the hypothesis. [EXPERIMENT.md](EXPERIMENT.md) specifies the study, and
[PROTOCOL.md](PROTOCOL.md) records the frozen training and analysis decisions.

## Reproduce the study

Run from the repository root on Linux with Python 3.12. The measured host
provided NumPy, SciPy, and Matplotlib as system packages at the versions in
`requirements.txt`. The steps below use those packages and install CPU
PyTorch 2.7.1 into a temporary environment. For an accelerator, install the
matching CUDA build and use one training worker per device.

```bash
python3 -m venv --system-site-packages /tmp/toroidal-ablation-venv
source /tmp/toroidal-ablation-venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The measured runs used the following commands and the checked-in JSON configs.
The smoke configuration writes training and validation metrics only. Each
sweep trains all of its models before reading final test metrics.

```bash
study=/tmp/toroidal-ablation-study
export TOROIDAL_PYTHON=/tmp/toroidal-ablation-venv/bin/python
mkdir -p "$study"

"$TOROIDAL_PYTHON" -m toroidal.run train --config configs/smoke.json \
  --output "$study/smoke" --device cpu --workers 6

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash scripts/run_study.sh "$study" 12 cpu

export MPLCONFIGDIR="$study/matplotlib"
"$TOROIDAL_PYTHON" -m toroidal.analyze --main "$study/main" \
  --extension "$study/extension" --output "$study/analysis"
```

For the primary sweep alone, run the `train` and `evaluate` commands from
[run_study.sh](scripts/run_study.sh) with `configs/main.json`, then omit
`--extension` when analyzing. The runner skips completed run artifacts if the
source, config, split, and runtime match the manifest. It rewrites partially
finished runs from their original seeds. Results are deterministic on the
tested CPU runtime, apart from timings. Accelerator kernels and different
software versions can yield different floating-point results.

Each sweep directory contains the manifest, exact pair indices for each split,
per-run JSON metadata, raw JSONL logs at 200-step intervals and endpoints,
final checkpoints, and evaluated results. The analysis directory contains CSV
tables and six numbered figures in both PDF and PNG. Raw artifacts and
checkpoints are kept under `/tmp`. The `results/` directory contains compact
text tables for reference. See [REPORT.md](REPORT.md) for the findings.

## Optional CUDA backend check

On the measured host, the NVIDIA device files were exposed when the command
ran outside the workspace sandbox. Install the CUDA 12.8 build in a separate
temporary environment, then run the following command with GPU access. The
configuration exercises both endpoint geometries and both addition tasks
using training and validation data.

```bash
python3 -m venv --system-site-packages /tmp/toroidal-ablation-cuda-venv
/tmp/toroidal-ablation-cuda-venv/bin/python -m pip install --no-cache-dir \
  torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128

PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH=/tmp/toroidal-ablation-study/cuda-cache \
  /tmp/toroidal-ablation-cuda-venv/bin/python -m toroidal.run train \
  --config configs/cuda-smoke.json --output /tmp/toroidal-ablation-study/cuda-smoke \
  --device cuda --workers 1
```

## Reproduce the five-dimensional follow-up

The follow-up uses all six values of k at d = 5 with the original split,
seeds, optimizer, and estimated compute cap. See [REPORT-d5.md](REPORT-d5.md)
and [results/d5](results/d5) for the results.

```bash
study=/tmp/toroidal-ablation-study
python_bin=/tmp/toroidal-ablation-venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

"$python_bin" -m toroidal.run train --config configs/d5.json \
  --output "$study/d5" --device cpu --workers 12
"$python_bin" -m toroidal.run evaluate --config configs/d5.json \
  --output "$study/d5" --device cpu
MPLCONFIGDIR="$study/matplotlib" "$python_bin" -m toroidal.analyze \
  --main "$study/d5" --output "$study/analysis-d5"
```

## Compile the Phase I LaTeX report

The [combined report source](notes/toroidal_ablation_phase_one.tex) uses both
checked-in results tables and archived mean learning curves. A TeX Live
installation with pdfLaTeX, Latin Modern and PGFPlots 1.18 can build the report
from the repository root. The commands use the system TeX Live binary on the
study host.

```bash
report_dir=/tmp/toroidal-ablation-phase-one-report
mkdir -p "$report_dir"
/usr/bin/pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$report_dir" \
  notes/toroidal_ablation_phase_one.tex
/usr/bin/pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$report_dir" \
  notes/toroidal_ablation_phase_one.tex
```

To regenerate the learning-curve table from the original JSONL logs, run
`python3 notes/export_phase_one_curves.py /tmp/toroidal-ablation-study`.
The archived table is sufficient for building the figures.

## Phase I Attempt 2

[PHASE1_ATTEMPT2.md](PHASE1_ATTEMPT2.md) specifies the fixed-update study.
The new entry point is `python -m toroidal.attempt2`. The original
`python -m toroidal.run` and Attempt 1 commands above reproduce the
FLOP-budget experiments.

Attempt 2 runs on zero-decay Adam for 30,000 successful updates per run.
It uses the checked-in configuration in [configs/attempt2](configs/attempt2).
The executed manifest and compact tables are recorded in
[results/attempt2](results/attempt2). On the study host, the complete output
root is `/var/tmp/toroidal-ablation-attempt2-spongn`. It contains the frozen
plan, per-attempt status, compressed JSONL trajectories, selected and progress
weight checkpoints, and portable spectral arrays. The checkpoint amendment
also stores Adam sidecars and supports exact resumption from complete pairs.
Earlier interrupted runs without Adam state restart from their recorded seed
with prior attempts retained. Explicit `--retry-failed` permits retrying
a recorded failure after investigating its cause.

The completed pilot, frozen runtime, and exact execution and resumption
commands are recorded in [notes/attempt2](notes/attempt2).

## Phase I Attempt 3

[PHASE1_ATTEMPT3.md](PHASE1_ATTEMPT3.md) specifies the 256-run scalar study.
The Attempt 1 and Attempt 2 commands above are independent of its entry point.
The [implementation record](notes/attempt3/IMPLEMENTATION.md) and
[results report](REPORT-ATTEMPT3.md) cover the immutable run plan, invariant
and recovery tests, hardware pilot, and output archive.

```bash
root=/var/tmp/toroidal-ablation-attempt3-spongn
export PYTHONDONTWRITEBYTECODE=1
/tmp/toroidal-ablation-venv/bin/python -m toroidal.attempt3 status --root "$root"
tail -n 20 "$root/execution.log"
```

The verified archive index is written as `analysis/checkpoint-index.csv`
under the durable root. Checkpoints include the model, optimizer states and
stream cursors. To copy the complete run archive and index from the host:

```bash
mkdir -p attempt3/analysis
remote=willbanks:/var/tmp/toroidal-ablation-attempt3-spongn
scp -r "$remote/runs" attempt3/
scp "$remote"/{manifest,plan,split,probe_ids}.json attempt3/
scp "$remote/analysis/checkpoint-index.csv" attempt3/analysis/
```

To reproduce on the same CUDA build, use a fresh output directory and the
software versions in the archived manifest. The following commands reuse
the recorded execution settings and pilot evidence. They run the study
before evaluating its held-out endpoints.

```bash
root=/tmp/toroidal-attempt3-reproduction
mkdir -p "$root"
jq '.execution' results/attempt3/manifest.json > "$root/execution-record.json"
export ATTEMPT3_TRAIN_PYTHON=/tmp/toroidal-ablation-cuda-venv/bin/python
export ATTEMPT3_ANALYSIS_PYTHON=/tmp/toroidal-ablation-venv/bin/python
"$ATTEMPT3_TRAIN_PYTHON" -m toroidal.attempt3 freeze --root "$root" --device cuda \
  --config configs/attempt3/study.json --execution-record "$root/execution-record.json" \
  --pilot-report results/attempt3/pilot-four-streams.json \
  --pilot-report results/attempt3/pilot-eight-streams.json
bash scripts/run_attempt3.sh "$root" cuda
```

The controller publishes the regenerated report in the current checkout.
Use a separate checkout when preserving the existing report there. The
separate archive intervention requires the original Attempt 2 files at the
path used in the controller.

## Phase II Branch B

[PHASE2.md](PHASE2.md) and [PHASE2_BRANCH_B.md](PHASE2_BRANCH_B.md) specify
the contractible Lie group study. Its dedicated entry point is
`python -m toroidal.phase2.b`.
The [implementation record](notes/phase2/b/IMPLEMENTATION.md) covers
correctness, execution and archive retrieval. See the
[Branch B report](REPORT-PHASE2-B.md) for status and results.

### Branch B Attempt 2

[PHASE2B_ATTEMPT2.md](PHASE2B_ATTEMPT2.md) specifies the four-arm study
of forward algebra and embedding optimization on independent paired panels.
Use `python -m toroidal.phase2.b.attempt2` for the follow-up. The
[implementation record](notes/phase2/b/attempt2/IMPLEMENTATION.md) covers
the validation-only pilots, replay, and checkpoint archive. The
[Attempt 2 report](REPORT-PHASE2-B-ATTEMPT2.md) records the study status
and results.

## Phase II Branch D

[PHASE2_BRANCH_D.md](PHASE2_BRANCH_D.md) specifies the Lie-group latent
diffusion study. Its entry point is `python -m toroidal.phase2.d`, which
provides the D0 commands (`d0-oracle`, `d0-train`, `d0-report`) and the D1
commands (`d1-evaluator`, `d1-pilot`, `d1-freeze`, `d1-run`, `d1-audit`,
`d1-evaluate`, `d1-control`, `d1-tables`). The
[implementation record](notes/phase2/d/IMPLEMENTATION.md) covers the
kernels, determinism and storage. The [Branch D report](REPORT-PHASE2-D.md)
has the D0 gate and the D1 results, and the
[scientific note](notes/phase2/d/SCIENTIFIC-NOTE.md) gives the
interpretation. D2 and D3 are not authorized.
