# Phase I Attempt 2 results

**1,040 of 1,040 planned runs evaluated.**
This report covers the all tranche. It contains
0 recorded failures.

Attempt 2 used the original operand pairs, split and eight seeds and
changed the optimizer and stopping protocol. The previous test results
informed the design, so this is exploratory reuse of one split.
See [the specification](PHASE1_ATTEMPT2.md) and the
[implementation and pilot record](notes/attempt2/IMPLEMENTATION.md).

## Protocol and verification

Two separate categorical embeddings sum into the lifted state. The three
residual blocks and linear classifier read the original sine–cosine features
with intrinsic dimension d and feature dimension d+k. Width matching uses
the original Euclidean width 128 within each task and dimension.

All completed runs used 30,000 zero-decay Adam updates, batch size 256,
FP32, and the common validation logging schedule. The primary outcome is
terminal test cross-entropy. The validation-selected checkpoint uses
minimum validation cross-entropy, with ties assigned to the earliest step.
The largest absolute within-task-and-dimension parameter mismatch was
0.382% among evaluated main runs.

The audit checked sampled-batch fingerprints, successful update counts,
analytical compute, selection, checkpoint availability, and test-set
isolation in training logs. The [correctness transcript](results/attempt2/correctness.log)
records invariant and optimizer-trajectory errors.

## Main results

The interval procedure retains the 114 planned comparisons.
The table gives observed mean rankings among evaluated periodic settings
with available baselines. The results tables include all evaluated
configurations and every available paired seed difference.

| Task | d | Euclidean loss | Best periodic k | Periodic loss | Gain | Simultaneous 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| integer | 1 | 3.576 | 1 | 4.386 | -0.810 | [-2.346, 0.725] |
| integer | 2 | 2.072 | 1 | 2.349 | -0.278 | [-2.510, 1.955] |
| integer | 3 | 1.609 | 1 | 1.129 | 0.480 | [-0.991, 1.951] |
| integer | 5 | 0.436 | 4 | 0.502 | -0.066 | [-2.131, 1.998] |
| integer | 32 | 7.769 | 8 | 0.942 | 6.827 | [-6.121, 19.775] |
| integer | 100 | 4.361 | 3 | 1.692 | 2.669 | [-4.711, 10.050] |
| modular | 1 | 3.546 | 1 | 3.785 | -0.238 | [-1.739, 1.262] |
| modular | 2 | 3.327 | 1 | 2.880 | 0.447 | [-3.842, 4.735] |
| modular | 3 | 2.415 | 1 | 3.045 | -0.630 | [-8.600, 7.340] |
| modular | 5 | 3.958 | 1 | 3.083 | 0.874 | [-7.147, 8.896] |
| modular | 32 | 1.406 | 2 | 0.841 | 0.564 | [-5.091, 6.219] |
| modular | 100 | 0.303 | 3 | 0.318 | -0.015 | [-0.689, 0.659] |

The evaluated results did not establish a practical gain with the planned interval rule.

12 evaluated contrasts had simultaneous intervals entirely below zero.

Simultaneous interval classifications were 12 harm, 102 inconclusive.
A bound below 0.05 nats excludes a benefit of that size under the interval
model. The sign-test sensitivity has limited power with eight paired seeds
and a Holm correction over the planned family.

The validation rule selected initialization in 230 of
1,008 evaluated main runs. The selected checkpoint had lower
test loss than the terminal checkpoint in 773 runs. The
per-configuration table reports the fractions reaching 50%, 90%, and 99%
terminal test accuracy, and per-run tables retain both endpoints.

## Initialization and learning-rate diagnostic

This separate modular-addition comparison uses one-dimensional models.
Gaussian runs at 0.003 come from the main sweep. Uniform phase initialization
changes only the periodic phase entries with other weights held fixed for
a paired seed. The diagnostic table is descriptive.

| k | Initializer | LR | Seeds | Train accuracy | Test accuracy | Test loss |
|---:|---|---:|---:|---:|---:|---:|
| 0 | gaussian | 0.0003 | 8 | 1.8% | 0.6% | 4.756 |
| 0 | gaussian | 0.003 | 8 | 11.5% | 7.8% | 3.546 |
| 1 | gaussian | 0.0003 | 8 | 2.4% | 0.7% | 4.635 |
| 1 | gaussian | 0.003 | 8 | 7.3% | 4.2% | 3.785 |
| 1 | uniform | 0.0003 | 8 | 2.3% | 0.7% | 4.643 |
| 1 | uniform | 0.003 | 8 | 6.2% | 3.4% | 3.818 |

## Representation diagnostics

At the terminal checkpoint, 1,361 of 1,872 analyzed
periodic embedding tables had a within-table shuffled-token p-value
at most 0.05. This adjustment is within each table and checkpoint. The
spectral index also records zero-frequency concentration, dominant
frequencies, and the largest shared nonzero score at a common coordinate.
Low coherence leaves distributed or nonlinear solutions possible.

The named spectral arrays provide periodic spectra, shuffled-token maxima,
and normalized real-coordinate spectra with variance flags. Small-dimension
figures use seeds at the best, median and worst validation ranks within
condition. The latent comparison table reports quotient-aware distances and
classifier prediction diversity for selected modular models.

## Limitations and conclusion

These intervals quantify training-seed variability on one fixed split.
Matching update counts produces different compute costs, and the difference
from Attempt 1 reflects both the optimizer and the stopping rule. The
common validation-step comparison uses available archived logs.

A further mechanistic study could distinguish learning dynamics, phase structure, and readout behavior while holding the architecture fixed.

## Reproduce and inspect

The durable artifact root is /var/tmp/toroidal-ablation-attempt2-spongn. The analysis directory contains
endpoint figures, paired contrasts, the heatmap, learning curves versus
updates and compute, per-seed scatter, resource and norm plots, spectral
data and plots, and the targeted diagnostic figure. Checkpoints and
compressed JSONL trajectories are under its runs directory.

The frozen [manifest](results/attempt2/manifest.json) and
[plan](results/attempt2/plan.json) record the source revision, settings, pilot,
provenance, commands, and run IDs.

## Checkpoint archive

The machine-readable checkpoint index is /var/tmp/toroidal-ablation-attempt2-spongn/analysis/checkpoint-index.csv.
Paths in the index are relative to /var/tmp/toroidal-ablation-attempt2-spongn. The index lists the run, attempt,
step, checkpoint roles, model and Adam paths, file sizes, SHA-256 hashes,
and frozen batch-order fingerprint. It covers initialization, all six
milestones, validation-selected checkpoints, and retained interrupted attempts.

The archive contains 8,405 model checkpoints, of which
7,466 have Adam sidecars. 920
of 1,040 trained runs have complete Adam archives.
Older positive-step checkpoints without Adam state are marked explicitly.
The checkpoint amendment changed artifact retention after training had
begun. Previously completed runs were preserved and were never retrained
to reconstruct Adam moments. The original frozen training settings remain
in effect.
