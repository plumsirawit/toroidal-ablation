# Phase II Branch B results

120 of 120 main runs reached the terminal endpoint. 0 main runs recorded failures. The archive index contains 1,659 model and optimizer packets. 0 of six contrasts cleared the 0.05-nat practical threshold with the simultaneous intervals. 0 intervals supported harm. 2 additional contrasts excluded a gain of 0.05 nats, and 4 remained inconclusive.

## Design

The study used 30,000 FP32 Adam updates, batch size 256, and 12 paired fresh seeds on a single seeded split. Both operand roles had independent categorical embeddings. All models used three residual blocks, width 128, and three categorical heads. The loss was the mean of the three coordinate losses. Nonabelian models used the first-kind Heisenberg product in fusion and residuals and left-trivialized Adam on the two tables. The Euclidean models reduced to dense ordinary Adam.

The frozen partition contains 10,155 train, 2,733 validation and 2,737 test ordered pairs. Reversed pairs stay together. Vocabulary and component maps are frozen, with an exact known-coordinate oracle for each task. Uniform joint chance is 0.137% for B-add and 0.049% for B-nc. These are uniform-guess references. B-nc component 3 validation omits -12, 11, 12. B-nc component 3 test omits -12, 11.

## Terminal test comparisons

A positive gain is the matched Euclidean loss minus the candidate loss. Two-sided
paired Student intervals use a family of six and a practical threshold of
0.05 nats per component. The estimand averages completed
seed pairs on this split. The sample is small and uncertainty is conditional on
the shared split.

| Task | Candidate | Control | Pairs | Gain | Pointwise 95% | Simultaneous 95% | Outcome |
|---|---|---|---:|---:|---:|---:|---|
| B-add | H3 | R3 | 12/12 | 0.0006 | [-0.1674, 0.1686] | [-0.2442, 0.2455] | inconclusive |
| B-add | H3xR2 | R5 | 12/12 | -0.0007 | [-0.0021, 0.0006] | [-0.0027, 0.0012] | practical gain excluded |
| B-add | H5 | R5 | 12/12 | 0.0001 | [-0.0004, 0.0006] | [-0.0007, 0.0008] | practical gain excluded |
| B-nc | H3 | R3 | 12/12 | -0.0330 | [-0.1007, 0.0346] | [-0.1317, 0.0656] | inconclusive |
| B-nc | H3xR2 | R5 | 12/12 | 0.0589 | [-0.0456, 0.1635] | [-0.0935, 0.2114] | inconclusive |
| B-nc | H5 | R5 | 12/12 | 0.0403 | [-0.0355, 0.1161] | [-0.0702, 0.1508] | inconclusive |

| Task | Group | Seeds | Parameters | Terminal test loss | Terminal joint | Selected test loss | Selected joint | Terminal train joint | B-nc reversal joint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B-add | R3 | 12/12 | 3,555 | 0.2050 | 78.99% | 0.1931 | 80.40% | 79.53% | — |
| B-add | H3 | 12/12 | 3,555 | 0.2044 | 81.17% | 0.1936 | 81.94% | 82.15% | — |
| B-add | R5 | 12/12 | 5,651 | 0.0005 | 99.97% | 0.0005 | 99.97% | 100.00% | — |
| B-add | H3xR2 | 12/12 | 5,651 | 0.0012 | 99.96% | 0.0012 | 99.96% | 100.00% | — |
| B-add | H5 | 12/12 | 5,651 | 0.0004 | 99.97% | 0.0004 | 99.97% | 100.00% | — |
| B-nc | R3 | 12/12 | 3,619 | 0.8322 | 16.67% | 0.7978 | 17.19% | 17.83% | 15.69% |
| B-nc | H3 | 12/12 | 3,619 | 0.8652 | 12.48% | 0.8550 | 12.60% | 12.88% | 11.36% |
| B-nc | R5 | 12/12 | 5,747 | 0.1318 | 85.93% | 0.1015 | 88.46% | 89.26% | 86.80% |
| B-nc | H3xR2 | 12/12 | 5,747 | 0.0728 | 93.22% | 0.0400 | 96.39% | 94.73% | 93.50% |
| B-nc | H5 | 12/12 | 5,747 | 0.0915 | 91.07% | 0.0747 | 92.96% | 93.18% | 91.37% |

On B-add at d=5, R5 reached 99.97% mean joint accuracy. The additive baseline was near saturation. On B-nc at d=5, mean joint accuracy was 85.93% for R5 and 93.22% for H3xR2 and 91.07% for H5. These accuracy differences are descriptive.

The per-run tables include all component accuracies, joint and component margins,
reversal-sensitive outcomes and the earliest minimum-validation-loss endpoint.
The reversal column uses ordered pairs whose target changes when operands are
swapped.

## Validation-only capacity and horizon check

The task-level gate used 80% mean joint training accuracy and 50% Euclidean
mean joint validation accuracy at width 128. The spec fixes both groups, the
first four seeds, and the 100,000-step horizon. The width-512 checkpoints at
30,000 and 100,000 compare capacity and horizon. The width-128 models continued
from the original 30,000-step optimizer state.

| Task | Group | Mean training joint | Mean validation joint |
|---|---|---:|---:|
| B-add | R3 | 79.53% | 79.27% |
| B-add | H3 | 82.15% | 81.45% |
| B-add | R5 | 100.00% | 99.97% |
| B-add | H3xR2 | 100.00% | 99.97% |
| B-add | H5 | 100.00% | 99.96% |
| B-nc | R3 | 17.83% | 16.70% |
| B-nc | H3 | 12.88% | 11.96% |
| B-nc | R5 | 89.26% | 86.33% |
| B-nc | H3xR2 | 94.73% | 93.54% |
| B-nc | H5 | 93.18% | 91.27% |

| Task | Width | Group | Seeds | 30k validation joint | 100k train joint | 100k validation joint |
|---|---:|---|---:|---:|---:|---:|
| B-add | 128 | R3 | 4 | 68.79% | 78.69% | 78.21% |
| B-add | 128 | H3 | 4 | 72.65% | 78.84% | 78.58% |
| B-add | 512 | R3 | 4 | 69.58% | 79.24% | 77.77% |
| B-add | 512 | H3 | 4 | 66.99% | 76.93% | 76.59% |
| B-nc | 128 | R3 | 4 | 13.77% | 40.59% | 37.94% |
| B-nc | 128 | H3 | 4 | 12.36% | 22.56% | 20.41% |
| B-nc | 512 | R3 | 4 | 17.07% | 35.79% | 32.67% |
| B-nc | 512 | H3 | 4 | 14.59% | 27.84% | 25.81% |

The B-nc width-512 Euclidean diagnostic remained below 50% mean joint validation accuracy at 100,000 updates. Results for this task should be read in the context of that weak baseline. All B-nc width-512 seeds remained below 80% joint training accuracy. The d=3 diagnostic remains uninformative about practical performance with adequately fitted models.

Skipped continuations due to unavailable primary checkpoints total 0.
The diagnostic cohorts contributed 0 recorded failures.
The durable diagnostic plan records all gate values and resolved arms.

## Mechanistic diagnostics

The archive includes activation and embedding coordinates, fusion and residual
bracket terms, Jacobian singular values, coordinate and left-basis gradients,
Adam moment norms and embedding-update displacements at scheduled milestones.
The 1,868 embedding alignments used training-only probe tokens for
fitting and disjoint vocabulary IDs for evaluation. The model's training pairs
can contain any vocabulary ID. The class-centroid probes used only training
pairs for fitting. Distances use Euclidean storage coordinates, and the token
targets are the original vocabulary triples. Alignment and separation leave
the implemented algorithm underdetermined.

| Task | Group | Embedding affine RMSE | Constant probe RMSE | Fusion prototype joint | Final prototype joint |
|---|---|---:|---:|---:|---:|
| B-add | R3 | 0.673 | 1.461 | 15.64% | 10.72% |
| B-add | H3 | 0.677 | 1.461 | 4.55% | 4.00% |
| B-add | R5 | 0.205 | 1.461 | 49.13% | 37.97% |
| B-add | H3xR2 | 0.152 | 1.461 | 35.02% | 10.92% |
| B-add | H5 | 0.167 | 1.461 | 35.91% | 3.60% |
| B-nc | R3 | 1.123 | 1.461 | 1.18% | 3.56% |
| B-nc | H3 | 1.145 | 1.461 | 0.48% | 2.99% |
| B-nc | R5 | 0.769 | 1.461 | 3.49% | 29.91% |
| B-nc | H3xR2 | 0.720 | 1.461 | 2.38% | 6.76% |
| B-nc | H5 | 0.684 | 1.461 | 2.30% | 5.53% |

The fixed-weight intervention turned off bracket terms in fusion and all
residuals. The weights, width and decoder were held fixed. This tests the
trained model's dependence on the bracket terms. It leaves the causal effect of
using an intrinsic optimizer during training unresolved.

| Task | Group | Mean loss increase when brackets are removed | Exact prediction agreement |
|---|---|---:|---:|
| B-add | R3 | 0.0000 | 100.00% |
| B-add | H3 | 25.7740 | 35.51% |
| B-add | R5 | 0.0000 | 100.00% |
| B-add | H3xR2 | 13.8174 | 32.02% |
| B-add | H5 | 20.6444 | 19.56% |
| B-nc | R3 | 0.0000 | 100.00% |
| B-nc | H3 | 20.5067 | 16.54% |
| B-nc | R5 | 0.0000 | 100.00% |
| B-nc | H3xR2 | 28.7432 | 16.57% |
| B-nc | H5 | 39.5740 | 10.28% |

## Compute and limits

| Task | Group | Train GFLOPs | Training seconds | Evaluation seconds | Inference ms per 256 (pilot) |
|---|---|---:|---:|---:|---:|
| B-add | R3 | 122.5 | 72.69 | 4.44 | 1.8368 |
| B-add | H3 | 123.1 | 99.86 | 4.57 | 2.4029 |
| B-add | R5 | 196.9 | 74.35 | 4.29 | 1.5897 |
| B-add | H3xR2 | 197.5 | 96.48 | 3.94 | 2.3511 |
| B-add | H5 | 197.9 | 98.77 | 5.17 | 2.4328 |
| B-nc | R3 | 125.8 | 69.05 | 5.21 | 1.5771 |
| B-nc | H3 | 126.5 | 95.28 | 4.37 | 2.3865 |
| B-nc | R5 | 201.7 | 66.87 | 3.11 | 1.6221 |
| B-nc | H3xR2 | 202.4 | 96.23 | 3.97 | 2.3443 |
| B-nc | H5 | 202.8 | 97.67 | 4.36 | 2.4344 |

Resource figures include a nominal operation proxy and measured shared-device
timing. The inference pilot timed 100 forwards after 20 warm-ups on batches of
256 validation pairs. The main exposure control was equal steps and batch
size. The nonabelian architecture and the embedding optimizer change together.
Loss gains on weak joint fit have limited practical value.

## Artifacts and reproduction

The frozen [manifest](results/phase2/b/manifest.json) records the split,
vocabulary, settings, source hashes, paired minibatch fingerprints, actual
commands, Adam basis and hardware. Durable outputs are at `/var/tmp/toroidal-ablation-phase2b-spongn` on willbanks.
Weights and moments are in `runs/` and `diagnostic/`. The portable index is
`analysis/checkpoint-index.csv` with paths relative to the archive root,
packet roles, SHA-256 hashes, byte sizes and resume availability. Raw curves
reside next to the packets. The plots are `analysis/endpoints_and_resources.pdf`,
`analysis/paired_contrasts.pdf`, `analysis/learning_and_mechanism.pdf` and
`analysis/capacity_and_horizon.pdf` when the validation gate triggers.
The [implementation record](notes/phase2/b/IMPLEMENTATION.md) gives launch,
resume and export commands.
