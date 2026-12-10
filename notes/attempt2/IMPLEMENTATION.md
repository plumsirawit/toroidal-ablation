# Attempt 2 implementation

[Toroidal model and data](../../toroidal/model.py) are shared with Attempt 1.
In exact arithmetic, for a lattice shift (m), the sine and cosine features
satisfy (Psi_k(z+m)=Psi_k(z)). A residual branch therefore receives the
same input and (P(z+m)=P(z)+m). Applying this identity through the residual
chain and using the invariant features in the decoder gives identical logits
and loss. The differential of the translation is the identity, so the
lifted gradients and parameter gradients agree wherever the objective is
differentiable. PyTorch selects the same ReLU subgradient when its exact
inputs agree.

Zero-decay Adam updates both translated lifts by the same amount, by
induction on the first and second moment states. It therefore preserves the
integer difference. Decoupled decay multiplies the difference by
(1-etalambda), which can break invariance. This reasoning concerns the
periodic entries of the embedding tables. The optimization path keeps
lifted coordinates throughout.

For compute accounting, Attempt 2 uses the original analytical formula
and retains its 15 nominal operations per parameter for Adam. This
simplification excludes metric evaluation, transfers, and memory traffic.
Timing is recorded separately. Gradient norms are measured without
clipping. The latent probe uses fixed pairs from train and validation and
stores pooled wrapped-phase histograms at each layer.

The training controller prioritizes the 272-run core tranche covering
(k=0,1,d) within each dimension, with duplicates removed. It then trains
736 remaining main runs and 32 extra diagnostic runs. The 16 reused
diagnostic runs have explicit aliases in the frozen manifest. Evaluation
for a tranche requires every run to have finished or to have a recorded
failure. The full controller evaluates once all three tranches are resolved.

The character null shuffles the 97 token rows together within the analyzed
table, independently of other tables and checkpoints. Its maximum spans all
periodic coordinates and all 96 nonzero frequencies, with 256 reproducibly
seeded permutations. The reported coordinate p-values use this table-wise
null and a plus-one adjustment. For real embeddings the one-sided power
spectrum uses positive frequencies 1 through 48, with zero-variance
coordinates marked separately.

## Hardware pilot and execution choice

The host reports `willbanks`, one NVIDIA RTX PRO 5000 Blackwell, driver
615.71.09, and 48,935 MiB total memory in the device query. CUDA PyTorch is
2.7.1+cu128 with Python 3.12.3. The CPU reference uses PyTorch 2.7.1+cpu.
The initial shared-GPU query showed 2,004 MiB free before the prior workload
cleared. The stream-pilot monitor reported a minimum of 45,638 MiB free
and utilization of 0–100% across sampled times, including
setup, logging and shutdown. The parent shell had no SLURM reservation
variables. The study runs as an unprivileged user service on the same host,
with its artifacts on a local filesystem outside the home quota.

Each endpoint pilot trains on the original split with the validation-only
logging path. CPU eager, CUDA eager, and CUDA single-graph pilots used 400
steps at the endpoints of \(d=1,5,32,100\). The selected eight-stream mode
used 1,200 steps and the same seed count per group as the study. Its peak
PyTorch reserved GPU memory across pilot groups was
2,186 MiB.
The small groups delivered 1,050–2,948
model updates per training second, including graph setup. Its end-to-end
group pilot times were 6.0–10.8
seconds. Throughput at 30,000 updates can differ as setup is amortized.
Training time and memory fields describe the shared execution group, and
per-run end-to-end time also includes metric evaluation and checkpointing.
The runtime choice used timing, memory and trajectory checks.

An early one-circle test underestimated the cosine margin because its
reference omitted one factor of \(2\pi\) from the decoder scaling. The
corrected finite-scale reference classified every pair. A prototype
vectorized weight bank showed FP32 differences as large as 0.0821 in logits
and 0.0114 in parameters after 65 updates, so it was removed. The initial
stream pilot used a shared CUDA capture stream and hit a CUDA illegal
memory access. Each model now owns its capture stream and its cuBLAS
workspace. The repeated stream test gave bitwise agreement with
independently executed graphs for all tested 80-step trajectories.
These corrections occurred before the study freeze.

The [test log](../../results/attempt2/correctness.log) records tolerances,
maximum observed errors, and reference results. Detailed timing pilots
are in [results/attempt2](../../results/attempt2).

## Execute or resume

The [frozen manifest](../../results/attempt2/manifest.json) records the exact
commands, initial training code commit, hashes and backend. The study root is
`/var/tmp/toroidal-ablation-attempt2-spongn` on `willbanks`. It is private to the
host account and lives outside the home quota. The service has uncapped
task-level CPU quota and memory limits. Other host processes can share the
accelerator and the CPU.

Use the frozen command to resume an interrupted service. Include
`--retry-failed` only for an investigated failure that merits retrying with
the same protocol. Each restart preserves the prior attempt directory and
starts the interrupted training trajectory from its original seed. On a
fresh launch, the output root must be empty prior to freezing. For fresh
reproduction, select a new root, run the correctness suite and pilots, and
freeze the same settings there.

Use the status command to read current completion counts without touching
test metrics.

```bash
root=/var/tmp/toroidal-ablation-attempt2-spongn
cpu=/tmp/toroidal-ablation-venv/bin/python
"$cpu" -m toroidal.attempt2 status --root "$root"
tail -n 20 "$root/execution.log"
```

The training service runs the three tranches, held-out evaluation, endpoint
analysis and representation analysis in that order. After it exits cleanly,
`scripts/finalize_attempt2.sh` audits every resolved run and publishes the
reports and compact result tables to the repository. Its log is
`finalization.log` in the durable root. If interrupted after analysis,
regenerate the reports with:

```bash
"$cpu" -m toroidal.attempt2.report --root "$root" --repository "$PWD"
```

If a failed transient unit is still registered, clear its failed state
with `systemctl --user reset-failed toroidal-attempt2-spongn.service` before
reissuing the frozen launch command. Start the finalizer again if its earlier
watch ended before a successful run. From the repository root:

```bash
systemd-run --user --unit=toroidal-attempt2-report-spongn --working-directory="$PWD" \
  --setenv=ATTEMPT2_ANALYSIS_PYTHON=/tmp/toroidal-ablation-venv/bin/python \
  bash scripts/finalize_attempt2.sh "$root" toroidal-attempt2-spongn.service
```

## Artifact formats

Each run ID has an attempt directory with a status record, a compressed
JSONL curve, and step-indexed PyTorch state dictionaries. The successful
run's `trained.json` binds the validation-selected and terminal checkpoints
to their recorded metrics. Evaluation outputs are separate from run
trajectories. The study's test examples are opened by the evaluate stage.

The spectral index gives the filename and the task, geometry, seed,
operand table and checkpoint. In each NPZ file, periodic coherence has
shape `[97, k]`, indexed by frequency 0 through 96 and zero-based periodic
coordinate. The periodic frequency, maxima and adjusted p-value arrays
index the same coordinates. The null array is the vector of 256
shuffled-token maxima. Euclidean power has shape `[48, d-k]`, indexed by
positive frequency 1 through 48 and zero-based Euclidean coordinate.
Separate arrays identify the peak frequency and exact zero-variance
coordinates. Checkpoint step 0, 5,000, 20,000 and both evaluation endpoints
are analyzed, with overlapping checkpoints stored once.

The unadjusted marginal endpoint intervals, seed-paired pointwise
intervals and 114-contrast simultaneous intervals are distinct. The
secondary accuracy plot reports pointwise intervals for within-seed
differences. The supplementary learning-curve table and PDF cover every
evaluated geometry and weight completed seeds equally.

## Checkpoint retention amendment

The requested optimizer archive supplements the original frozen manifest
without editing its plan or experimental settings. The initial launcher
used the specification's deterministic restart policy. That version
recorded model weights at initialization, every prescribed milestone
and the minimum-validation-loss endpoint. Its positive-step Adam moments
were never written to disk and cannot be recovered from its model weights.
Those finished runs are retained exactly as recorded.

Under the amendment, the same model weight files have companion
`*.adam.pt` files with Adam parameters and first and second moments. Step
zero has the optimizer configuration and an empty state. A committed
resume-point record binds the checkpoint pair, update cursor, best
validation state and batch-index digest. On interruption the trainer
resumes from the most recent complete pair, restores the validation
selection and curve prefix, and retains the earlier attempt. Legacy
interrupted runs without a checkpoint pair still restart from seed.
Completed runs are skipped in both modes.

The full report names the durable `analysis/checkpoint-index.csv`. Paths
in the index are relative to the study root. The index differentiates
initialization, milestone, terminal, validation-selected and archived
checkpoints. It includes optimizer availability, the batch cursor, and
file sizes and SHA-256 hashes when verified. The root also contains a
checkpoint amendment linking the new source to the original manifest,
and a handoff record identifying all previously completed runs.
