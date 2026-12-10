# Phase I Attempt 3 results

256 of 256 runs were trained, evaluated and audited, with 0 recorded failures. All completed runs had 30,000 updates. The checkpoint index contains 2,486 model/optimizer packets and the paired table contains 464 measured seed differences.

## Protocol

This exploratory experiment reused the original split and eight paired seeds.
All arms used categorical inputs, the original Gaussian backbone
initialization, fixed updates and zero-decay Adam in FP32. The two controls
are Euclidean E00 and the original degree-one toroidal F06. The fixed arms
trained independently. The stochastic arm used a single sampled integer
triple per batch, with one exact conditional enumeration for each scheduled
logit update and independently stepped Adam states. The terminal MAP
endpoint is primary and the earliest minimum-validation MAP checkpoint is
secondary. The stochastic arm used additional forward computations at each
post-warm-up update. See the [implementation record](notes/attempt3/IMPLEMENTATION.md).

| Task | Arm | Backbone width | Parameters | Estimated train GFLOPs |
|---|---|---:|---:|---:|
| modular | E00 | 128 | 1,543 | 56.20 |
| modular | F06 | 88 | 1,544 | 59.38 |
| modular | S00 | 88 | 1,571 | 171.13 |
| integer | E00 | 128 | 1,735 | 67.34 |
| integer | F06 | 80 | 1,736 | 71.08 |
| integer | S00 | 80 | 1,763 | 242.81 |

## Main outcomes

| Baseline | Meaningful gain | Harm | Gain excluded above 0.05 | Inconclusive | Insufficient |
|---|---:|---:|---:|---:|---:|
| E00 | 0 | 1 | 0 | 29 | 0 |
| F06 | 0 | 1 | 1 | 26 | 0 |

No comparison against the Euclidean baseline established a practical gain.

No comparison against the degree-one toroidal control established a practical gain.

The following comparisons had simultaneous intervals entirely below zero.

- Ordinary addition, S00 versus E00, gain -1.558 nats [-2.871, -0.245].
- Ordinary addition, S00 versus F06, gain -0.747 nats [-0.974, -0.521].

For ordinary addition, F10 versus F06 had a simultaneous upper limit of 0.044 nats, below the 0.05-nat practical threshold.


- **Modular addition.** The six degree-four placements ranged from 3.507 nats (F10) to 4.083 nats (F11). E00 averaged 3.546, F06 averaged 3.785, and S00 averaged 4.601 nats. Validation selected initialization in 8 of 8 S00 runs.
- **Ordinary addition.** The six degree-four placements ranged from 4.026 nats (F13) to 4.897 nats (F10). E00 averaged 3.576, F06 averaged 4.386, and S00 averaged 5.133 nats. Validation selected initialization in 0 of 8 S00 runs.

0 of 256 runs reached 50% terminal test accuracy. The highest terminal accuracy was 25.0%.

The fixed-degree grid is targeted, and repeated comparisons use a simultaneous
95% Bonferroni-adjusted paired Student interval family of size 58. The
one-sided sign sensitivity measures the direction of paired differences
relative to 0.05 nats and uses Holm adjustment across the planned family.
With eight independent pairs, the smallest unadjusted sign-test p-value is
1/256. The complete per-run exports retain both
endpoints, all seed values and 50%, 90% and 99% accuracy attainment fractions
in the configuration summary. A practical gain against F06 is an
architectural result. The MTLRH comparison is against E00.

| Task | Arm | Degrees | Seeds | Terminal loss | Terminal accuracy | Selected loss | Selected accuracy |
|---|---|---|---:|---:|---:|---:|---:|
| modular | E00 | Euclidean | 8 | 3.546 | 7.8% | 3.362 | 9.0% |
| modular | F01 | [-4, 1, 1] | 8 | 3.779 | 4.0% | 3.623 | 4.5% |
| modular | F02 | [-3, 1, 1] | 8 | 3.800 | 4.4% | 3.647 | 4.7% |
| modular | F03 | [-2, 1, 1] | 8 | 3.781 | 3.1% | 3.538 | 4.1% |
| modular | F04 | [-1, 1, 1] | 8 | 3.845 | 3.7% | 3.632 | 5.0% |
| modular | F05 | [0, 1, 1] | 8 | 4.013 | 2.2% | 3.785 | 3.3% |
| modular | F06 | [1, 1, 1] | 8 | 3.785 | 4.2% | 3.469 | 5.8% |
| modular | F07 | [2, 1, 1] | 8 | 3.872 | 3.2% | 3.550 | 4.8% |
| modular | F08 | [3, 1, 1] | 8 | 3.848 | 3.1% | 3.650 | 3.7% |
| modular | F09 | [4, 1, 1] | 8 | 3.803 | 3.2% | 3.558 | 3.9% |
| modular | F10 | [1, 4, 1] | 8 | 3.507 | 6.1% | 3.353 | 7.3% |
| modular | F11 | [1, 1, 4] | 8 | 4.083 | 2.9% | 3.800 | 3.9% |
| modular | F12 | [2, 2, 1] | 8 | 3.828 | 2.9% | 3.660 | 3.5% |
| modular | F13 | [2, 1, 2] | 8 | 3.741 | 3.9% | 3.563 | 4.5% |
| modular | F14 | [1, 2, 2] | 8 | 3.661 | 5.1% | 3.561 | 6.4% |
| modular | S00 | categorical | 8 | 4.601 | 0.4% | 4.588 | 1.0% |
| integer | E00 | Euclidean | 8 | 3.576 | 8.3% | 3.511 | 8.9% |
| integer | F01 | [-4, 1, 1] | 8 | 4.680 | 1.9% | 4.481 | 2.4% |
| integer | F02 | [-3, 1, 1] | 8 | 4.421 | 2.2% | 4.262 | 2.6% |
| integer | F03 | [-2, 1, 1] | 8 | 4.339 | 2.4% | 4.187 | 3.0% |
| integer | F04 | [-1, 1, 1] | 8 | 4.050 | 3.9% | 3.925 | 4.4% |
| integer | F05 | [0, 1, 1] | 8 | 4.214 | 3.7% | 4.068 | 3.9% |
| integer | F06 | [1, 1, 1] | 8 | 4.386 | 2.0% | 4.238 | 2.6% |
| integer | F07 | [2, 1, 1] | 8 | 4.542 | 1.6% | 4.320 | 2.5% |
| integer | F08 | [3, 1, 1] | 8 | 4.655 | 1.8% | 4.481 | 2.0% |
| integer | F09 | [4, 1, 1] | 8 | 4.562 | 2.0% | 4.342 | 2.4% |
| integer | F10 | [1, 4, 1] | 8 | 4.897 | 1.1% | 4.677 | 1.3% |
| integer | F11 | [1, 1, 4] | 8 | 4.306 | 3.6% | 4.229 | 4.2% |
| integer | F12 | [2, 2, 1] | 8 | 4.546 | 2.9% | 4.309 | 3.5% |
| integer | F13 | [2, 1, 2] | 8 | 4.026 | 3.2% | 3.888 | 3.7% |
| integer | F14 | [1, 2, 2] | 8 | 4.442 | 2.4% | 4.276 | 3.0% |
| integer | S00 | categorical | 8 | 5.133 | 0.2% | 5.135 | 0.4% |

## Degree selection

| Task | Baseline | Pairs | Mean gain (nats) | Simultaneous 95% interval | Outcome |
|---|---|---:|---:|---:|---|
| modular | E00 | 8/8 | -1.054 | [-2.449, 0.340] | inconclusive |
| modular | F06 | 8/8 | -0.816 | [-1.923, 0.291] | inconclusive |
| integer | E00 | 8/8 | -1.558 | [-2.871, -0.245] | harm |
| integer | F06 | 8/8 | -0.747 | [-0.974, -0.521] | harm |

Each run deployed its current MAP triple for evaluation. The terminal distribution had 4 runs with at least one zero degree and 10 with absolute product greater than four. Terminal layer entropies ranged over 1.89–2.18 nats. Uniform entropy is 2.197 nats. In the logged trajectories, 0 of 48 layers reached entropy below 0.5 nats before the temperature reached zero at step 25,000. See the archived probability traces, empirical degree frequencies and conditional loss profiles for the timing of specialization. The fixed controls were trained independently. Some learned triples have no independently trained counterpart.

| Task | Terminal MAP triple | Seeds |
|---|---|---:|
| integer | [-1, -4, -2] | 1 |
| integer | [-2, -3, -3] | 1 |
| integer | [-2, -4, -2] | 1 |
| integer | [-2, 3, -4] | 1 |
| integer | [-3, -3, 0] | 1 |
| integer | [0, -2, -4] | 1 |
| integer | [3, -2, 3] | 1 |
| integer | [3, 3, 4] | 1 |
| modular | [-2, -4, -1] | 1 |
| modular | [-3, -1, -4] | 1 |
| modular | [1, -2, 0] | 1 |
| modular | [1, -4, 4] | 1 |
| modular | [2, -1, -1] | 1 |
| modular | [4, -1, 1] | 1 |
| modular | [4, 2, 0] | 1 |
| modular | [4, 4, 4] | 1 |

## Mechanistic analysis

At the terminal checkpoint, 102 of 112 modular fixed-circle models and 0 of 8 modular S00 models had a shared-harmonic row-shuffle max-test p-value at most 0.05. This per-checkpoint calibration spans the 16 harmonics and 96 nonzero frequencies, and the across-run count is exploratory. The indexed arrays retain both embedding spectra, phase offsets and branch residuals. The selected terminal modular probes had median angular errors from 0.0062 to 0.2591 turns.

Scalar phase prototypes and ideal characters were fitted with training examples. Validation errors are evaluated as wrapped distances. The half-residue spacing applies to nearest ideal-phase decoding. Dense derivative maps use FP64 evaluation of the archived FP32 weights, with the ReLU derivative away from kinks and PyTorch's selected subgradient at a kink. 514 of 514 dense circle probes met the FP64 lift-error tolerance of 1e-7. Winding from ordered lookup samples depends on the interpolation. Branch assignments are stored at checkpoints. The gaps between checkpoints leave the timing and number of phase slips unidentified.

The representation analysis saved 2,006
spectral table records and 2,168 latent
stage records. Small groups use the prespecified seeds and the
best, median and worst validation-ranked runs. The dense probe uses
4,097 input points.

## Separate archive intervention

The original checkpoint reproduced modular validation loss 3.097 and test loss 3.089 nats.

| Frozen-encoder intervention | Seeds | Decoder features | Trainable parameters | Terminal loss | Selected loss |
|---|---:|---:|---:|---:|---:|
| degree_one | 3 | 2 | 1350 | 3.399 | 3.388 |
| exact_degree_four | 3 | 2 | 291 | 3.227 | 3.227 |
| trainable_degree_four | 3 | 2 | 1350 | 3.311 | 3.311 |
| harmonic_decoder_h1_to_h4 | 3 | 8 | 1932 | 2.860 | 2.860 |

Each arm held the archived embedding tables fixed. These post-hoc results describe the readout and processor changes on that representation under the probe schedule. The probe outcomes leave the cause of the original training behavior open.

## Interpretation and limits

The estimates reflect seed variation on a single reused split. The degree
grid was informed by earlier observations. Different fixed triples with
the same composition degree can learn different functions. Common harmonic
coherence alone leaves other parts of the computation unidentified. Step
matching holds sample exposure and optimizer updates fixed. The extra
stochastic work and differing gradient magnitudes complicate comparisons
of geometry, parameterization and compute.

The next scientific priority is to understand scalar-model fit, class-wise phase error and decoder capacity before a fresh confirmation or higher-dimensional sweep.

## Artifacts and reproduction

Durable checkpoints are in /var/tmp/toroidal-ablation-attempt3-spongn/runs on willbanks. The complete
machine-readable archive index is /var/tmp/toroidal-ablation-attempt3-spongn/analysis/checkpoint-index.csv and lists
paths relative to the run root, roles, bytes, SHA-256 and resume
availability. Each packet includes model weights, optimizer moments, RNG
stream fingerprints, metrics and validation selection. Trajectories and
mechanistic NPZ files are under the durable root. The analysis directory
contains `terminal_endpoints.pdf`, `paired_gains.pdf`,
`terminal_vs_selected.pdf`, `learning_and_resources.pdf`,
`harmonic_and_phase_evolution.pdf`, `processor_and_class_separation.pdf`,
and `degree_selection.pdf`.
The [frozen manifest](results/attempt3/manifest.json) records the actual
commands and runtime.
