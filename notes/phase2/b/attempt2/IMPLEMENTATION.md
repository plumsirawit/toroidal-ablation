# Branch B Attempt 2 implementation

The experiment follows [the Attempt 2 specification](../../../../PHASE2B_ATTEMPT2.md).
The prior Branch B package, manifests, reports and archive remain separate.

## Factor routing

The inherited width-128 backbone routes operand fusion and all three
residual products through either addition or the rank-one Heisenberg
product. The optimizer chooses its geometry separately. B01 differentiates
an additive forward pass and turns those coordinate gradients into
left-trivialized Heisenberg gradients. B10 differentiates the Heisenberg
forward pass and applies ordinary Adam in the storage coordinates.
B00 and B11 retain the original Branch B forward and update conventions.

The same seed produces identical initialization tensors across arms within
each task and panel. All floating-point training uses FP32. The two
optimizer parameter groups hold the real network weights and either
the persistent coordinate tables or temporary tangent increments.
PyTorch Adam advances once per minibatch, including moment decay for
unused embedding rows. Tangent increments are zeroed before every
optimizer update and composed on the right of each persistent table.

## Panels and test access

The master SeedSequence has entropy 24121102. Its 48 children each spawn
the vocabulary, grouped partition and training streams. An independent
stream supplies training-only probe selections. The freeze records any
advances made to resolve seed or fingerprint duplication.
The resolved 48 panels needed zero advances. Per-panel sizes range from
10,155 to 10,156 train, 2,733 to 2,734 validation and 2,735 to 2,737 test
pairs. The [panel table](../../../../results/phase2/b/attempt2/panels.csv)
contains the seeds, split sizes and fingerprints.

The grouped split uses the original shuffled coverage algorithm extended
to all three tasks. Reversal-equivalent ordered pairs stay together.
B-sym uses the exact symmetric bilinear form on the horizontal coordinates.
The tests check B-sym using a hand-set categorical model whose first ReLU
block implements the inverse central coordinate change on the integer grid.
The oracle is separate from training.

The freeze materializes only the train and validation files. It records
held-out class counts and fingerprints during deterministic generation.
The scorer regenerates held-out pairs and labels after every planned run
resolves and the checkpoint audit passes. Pilots use independently seeded
panels and the same fit-only loader.

## Correctness and execution

The [correctness transcript](../../../../results/phase2/b/attempt2/correctness.log)
records historical regressions and the final Attempt 2 tests. The
pre-freeze test harness normalized the metadata field naming the optimizer
basis when comparing against raw torch Adam. The failure in that first
comparison concerned the absent label in the reference state dictionary.
The follow-up uses the same numerical checks with that metadata normalized.

Each CUDA graph captures ten complete ordinary sequential updates. Each run
has its own model, dense Adam, minibatch buffer and CUDA stream. Concurrency
changes neither the number of updates nor the optimization procedure.
The scheduler completes all 12 task/arm combinations for a panel tranche
before starting the next. It rotates the task/arm execution order across
tranches to spread shared-host timing effects.

The [four-stream pilot](../../../../results/phase2/b/attempt2/pilot-four.json)
and [eight-stream pilot](../../../../results/phase2/b/attempt2/pilot-eight.json)
each covered 96 independent 1,200-update trajectories across the same
eight pilot panels. Summed update throughput was 1,222 and 1,205 updates
per second, respectively. Peak reserved CUDA memory was 2,128 and 2,146
MiB. The freeze uses four streams. The controller runs on willbanks through
the user service `toroidal-phase2b-attempt2-spongn`.
The training revision is `d662cda` and the freeze identity starts with
`6b6426cc9ce7`.

The reporting parser accepts the host's extra guest-time column in
`vmstat`. This reporting correction was made before held-out evaluation.
The report is written to the durable archive before checkout export.
A checkout quota error is recorded in `analysis/publication-status.json`
and the durable report stays available.
After evaluation, the report adds an interpretation of the observed
effects and distinguishes the descriptive accuracy and timing comparisons.
The freeze contains the original analysis fingerprints, and the archive
manifest contains the fingerprints used to render the final report.

## Replay and artifacts

The versioned packets include the complete persistent model, Adam
parameter groups and moments, current and best validation records, forward
and optimizer flags, data and source identities, and the next-batch cursor.
The latest intrinsic tangent direction is kept for diagnostic use. On
resumption the temporary increment is reset before the first Adam update.
The exact permutations are reproduced from the panel sampler seed and
verified against the frozen hash. Local integer minibatch caches in
`/tmp` can be regenerated.

New attempts keep interrupted prefixes by linking their committed packets
and copying their corresponding curve records. Terminal evaluation
depends on audit success. The complete archive records separate SHA-256
checksums and byte sizes for each indexed path.

The run root on willbanks is
`/var/tmp/toroidal-ablation-phase2b-attempt2-spongn`. The code, compact
tables and reports live in the repository. Data, weights, optimizer
states, raw curves and diagnostic arrays live under the run root.

The status and resume commands from the repository are:

```bash
root=/var/tmp/toroidal-ablation-phase2b-attempt2-spongn
/tmp/toroidal-ablation-venv/bin/python -m toroidal.phase2.b.attempt2 status --root "$root"
export PHASE2B2_TRAIN_PYTHON=/tmp/toroidal-ablation-cuda-venv/bin/python
export PHASE2B2_ANALYSIS_PYTHON=/tmp/toroidal-ablation-venv/bin/python
bash scripts/run_phase2_b_attempt2.sh "$root" cuda
```

Resume when the existing controller has stopped. To regenerate the
analysis and reports after the durable evaluator has completed:

```bash
/tmp/toroidal-ablation-venv/bin/python -m toroidal.phase2.b.attempt2.analyze \
  --root "$root" --repository "$PWD"
```

To copy the archive to a workstation:

```bash
scp -r willbanks:/var/tmp/toroidal-ablation-phase2b-attempt2-spongn ./phase2b-attempt2-archive
```

The source fingerprints, resolved seeds and exact freeze command are in
`manifest.json`. The script records the train and evaluation commands in
`commands.jsonl`. The portable checkpoint index is
`analysis/checkpoint-index.csv` after evaluation is unlocked.

The four-stream freeze command uses
`--device cuda --mode graph --group-size 4 --graph-steps 10` and
`--pilot-report results/phase2/b/attempt2/pilot-four.json`.
Use a fresh root when reproducing the freeze. The complete archive also
includes the class-count table, measured utilization logs and planned
earliest-validation-selection criteria.
