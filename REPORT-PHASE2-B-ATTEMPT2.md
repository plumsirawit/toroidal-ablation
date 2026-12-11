# Phase II Branch B Attempt 2

576 of 576 main trajectories completed. The audit
recorded 0 failures and indexed 5,705
model and Adam packets.

The mean B-nc B11 gain over B00 was 0.0091 nats per component across 48 of 48 paired panels. The paired Student 95% interval was [-0.0375, 0.0557] and the paired bootstrap sensitivity interval was [-0.0352, 0.0539]. The zero-threshold result was **inconclusive**. The 0.05-nat practical gain was **inconclusive**.

The replication leaves the practical gain uncertain. The effect estimate and its interval are the basis for this conclusion.

The original Branch B point estimate was +0.0589 nats per component on its single shared split. The fresh-panel estimate was 0.0091. This comparison of point estimates is descriptive. The B-nc algebra and optimizer main effects were -0.0082 and 0.0173, with simultaneous intervals [-0.0782, 0.0618] and [-0.0159, 0.0506]. The interaction estimate was -0.0030 with interval [-0.0665, 0.0605].

The B-nc optimizer-only arm reached 86.68% mean joint accuracy, and the reference reached 84.17%. This accuracy comparison is descriptive. The full B-sym gain was -0.0136, with simultaneous interval [-0.0287, 0.0016]. The full B-add interval was [-0.0051, 0.0038], and its reference reached 99.92% joint accuracy.

## Protocol

The independently seeded panel is the unit of inference. Each panel shared
one vocabulary, grouped split and minibatch order across all 12 cells. The
four arms received identical parameter initialization within a task and
panel. Training counts ranged from 10,155
to 10,156 ordered pairs. Controls kept reversed pairs together
and covered all training classes and tokens. The tasks used additive,
alternating bilinear and symmetric bilinear targets. B-sym is isomorphic
to addition after a nonlinear central coordinate change.

The first flag controls fusion and residual multiplication. The second
flag controls the Adam basis and embedding update. All arms use the same
width, depth, initialization and real-weight optimizer. B10 and B01 are
the hybrid controls. The persistent coordinates and both Adam moment
vectors are in the indexed packets. O=1 additionally preserves the last
actual tangent direction for interpretability and zeros temporary increments
before every new Adam update.

| Task | Validation panels with missing central class | Test panels with missing central class |
| --- | --- | --- |
| B-add | 0 | 0 |
| B-nc | 40 | 42 |
| B-sym | 47 | 46 |

## Statistical results

| Task | Effect | Family | Panels | Mean | SD | SE | Pointwise 95% | Family interval | Direction | 0.05-nat gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-add | full | secondary | 48 | -0.0006 | 0.0104 | 0.0015 | [-0.0037, 0.0024] | [-0.0051, 0.0038] | inconclusive | excluded |
| B-add | algebra | secondary | 48 | 0.0004 | 0.0089 | 0.0013 | [-0.0022, 0.0030] | [-0.0034, 0.0042] | inconclusive | excluded |
| B-add | optimizer | secondary | 48 | -0.0010 | 0.0077 | 0.0011 | [-0.0033, 0.0012] | [-0.0043, 0.0023] | inconclusive | excluded |
| B-add | interaction | secondary | 48 | 0.0003 | 0.0151 | 0.0022 | [-0.0041, 0.0047] | [-0.0062, 0.0068] | inconclusive | not defined |
| B-add | F_at_O0 | exploratory | 48 | 0.0003 | 0.0062 | 0.0009 | [-0.0015, 0.0021] | [-0.0015, 0.0021] | inconclusive | excluded |
| B-add | F_at_O1 | exploratory | 48 | 0.0006 | 0.0153 | 0.0022 | [-0.0039, 0.0050] | [-0.0039, 0.0050] | inconclusive | excluded |
| B-add | O_at_F0 | exploratory | 48 | -0.0012 | 0.0113 | 0.0016 | [-0.0045, 0.0021] | [-0.0045, 0.0021] | inconclusive | excluded |
| B-add | O_at_F1 | exploratory | 48 | -0.0009 | 0.0101 | 0.0015 | [-0.0038, 0.0020] | [-0.0038, 0.0020] | inconclusive | excluded |
| B-nc | full | primary | 48 | 0.0091 | 0.1604 | 0.0232 | [-0.0375, 0.0557] | [-0.0375, 0.0557] | inconclusive | inconclusive |
| B-nc | algebra | secondary | 48 | -0.0082 | 0.1627 | 0.0235 | [-0.0555, 0.0390] | [-0.0782, 0.0618] | inconclusive | inconclusive |
| B-nc | optimizer | secondary | 48 | 0.0173 | 0.0772 | 0.0111 | [-0.0051, 0.0398] | [-0.0159, 0.0506] | inconclusive | inconclusive |
| B-nc | interaction | secondary | 48 | -0.0030 | 0.1476 | 0.0213 | [-0.0459, 0.0398] | [-0.0665, 0.0605] | inconclusive | not defined |
| B-nc | F_at_O0 | exploratory | 48 | -0.0067 | 0.1791 | 0.0259 | [-0.0587, 0.0453] | [-0.0587, 0.0453] | inconclusive | excluded |
| B-nc | F_at_O1 | exploratory | 48 | -0.0097 | 0.1782 | 0.0257 | [-0.0615, 0.0420] | [-0.0615, 0.0420] | inconclusive | excluded |
| B-nc | O_at_F0 | exploratory | 48 | 0.0189 | 0.1104 | 0.0159 | [-0.0132, 0.0509] | [-0.0132, 0.0509] | inconclusive | inconclusive |
| B-nc | O_at_F1 | exploratory | 48 | 0.0158 | 0.1032 | 0.0149 | [-0.0141, 0.0458] | [-0.0141, 0.0458] | inconclusive | excluded |
| B-sym | full | secondary | 48 | -0.0136 | 0.0353 | 0.0051 | [-0.0238, -0.0033] | [-0.0287, 0.0016] | inconclusive | excluded |
| B-sym | algebra | secondary | 48 | -0.0090 | 0.0573 | 0.0083 | [-0.0256, 0.0077] | [-0.0336, 0.0157] | inconclusive | excluded |
| B-sym | optimizer | secondary | 48 | -0.0046 | 0.0538 | 0.0078 | [-0.0202, 0.0110] | [-0.0277, 0.0186] | inconclusive | excluded |
| B-sym | interaction | secondary | 48 | 0.0141 | 0.1067 | 0.0154 | [-0.0169, 0.0451] | [-0.0318, 0.0600] | inconclusive | not defined |
| B-sym | F_at_O0 | exploratory | 48 | -0.0160 | 0.0761 | 0.0110 | [-0.0381, 0.0060] | [-0.0381, 0.0060] | inconclusive | excluded |
| B-sym | F_at_O1 | exploratory | 48 | -0.0019 | 0.0805 | 0.0116 | [-0.0253, 0.0215] | [-0.0253, 0.0215] | inconclusive | excluded |
| B-sym | O_at_F0 | exploratory | 48 | -0.0116 | 0.0697 | 0.0101 | [-0.0319, 0.0086] | [-0.0319, 0.0086] | inconclusive | excluded |
| B-sym | O_at_F1 | exploratory | 48 | 0.0025 | 0.0814 | 0.0118 | [-0.0212, 0.0261] | [-0.0212, 0.0261] | inconclusive | excluded |

The B-nc full comparison is the single primary endpoint. The 11 secondary
contrasts use simultaneous Bonferroni-adjusted paired Student intervals.
Simple effects use exploratory pointwise intervals. The interaction
threshold concerns direction and uncertainty. The 0.05-nat threshold applies
to performance gains. The bootstrap resampled whole paired panels
20,000 times using seed 24121104.
The primary estimates use pairs with both arms available. The factorial
effects use panels with all four task arms. The all-12-cell complete-panel
sensitivity had 48 panels, a mean primary gain of 0.0091
and pointwise interval [-0.0375, 0.0557]. Missing and failed
members remain visible in the panel and status tables.

| Task | Arm | Pairs evaluated | Terminal loss | Terminal joint (%) | Selected loss | Selected joint (%) | Central accuracy (%) | Terminal train joint (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-add | B00 | 48/48 | 0.0020 | 99.92 | 0.0008 | 99.95 | 99.97 | 100.00 |
| B-add | B10 | 48/48 | 0.0017 | 99.94 | 0.0015 | 99.94 | 99.97 | 100.00 |
| B-add | B01 | 48/48 | 0.0032 | 99.87 | 0.0025 | 99.95 | 99.94 | 99.95 |
| B-add | B11 | 48/48 | 0.0026 | 99.94 | 0.0030 | 99.95 | 99.98 | 100.00 |
| B-nc | B00 | 48/48 | 0.1527 | 84.17 | 0.1289 | 86.49 | 84.57 | 87.84 |
| B-nc | B10 | 48/48 | 0.1594 | 83.72 | 0.1328 | 85.67 | 84.15 | 87.17 |
| B-nc | B01 | 48/48 | 0.1338 | 86.68 | 0.1080 | 88.35 | 86.98 | 89.76 |
| B-nc | B11 | 48/48 | 0.1436 | 84.69 | 0.1247 | 86.46 | 85.04 | 87.98 |
| B-sym | B00 | 48/48 | 0.0079 | 99.68 | 0.0074 | 99.70 | 99.78 | 99.96 |
| B-sym | B10 | 48/48 | 0.0239 | 98.81 | 0.0095 | 99.69 | 99.07 | 99.12 |
| B-sym | B01 | 48/48 | 0.0195 | 99.01 | 0.0074 | 99.72 | 99.18 | 99.33 |
| B-sym | B11 | 48/48 | 0.0214 | 98.56 | 0.0084 | 99.66 | 98.77 | 99.02 |

| Task | Arm | B-nc reversal-sensitive joint (%) | Central (%) | Symmetric-task reversal consistency (%) |
| --- | --- | --- | --- | --- |
| B-add | B00 | — | — | 99.93 |
| B-add | B10 | — | — | 99.93 |
| B-add | B01 | — | — | 99.84 |
| B-add | B11 | — | — | 99.93 |
| B-nc | B00 | 85.05 | 85.45 | — |
| B-nc | B10 | 84.36 | 84.82 | — |
| B-nc | B01 | 87.53 | 87.85 | — |
| B-nc | B11 | 85.30 | 85.66 | — |
| B-sym | B00 | — | — | 99.87 |
| B-sym | B10 | — | — | 98.72 |
| B-sym | B01 | — | — | 99.09 |
| B-sym | B11 | — | — | 98.56 |

The published per-panel tables retain central and other component
accuracies, paired accuracy differences and the attained distributions
at 50%, 80%, 90%, 95% and 99%. Joint accuracy requires every head to be correct.
The study assesses generalization to new ordered combinations drawn from
the fixed vocabulary.

## Learning and resource costs

| Task | Arm | First to 90% | Sustained 90% | Sustained right-censored | Missing |
| --- | --- | --- | --- | --- | --- |
| B-add | B00 | 48 | 48 | 0 | 0 |
| B-add | B10 | 48 | 48 | 0 | 0 |
| B-add | B01 | 48 | 48 | 0 | 0 |
| B-add | B11 | 48 | 48 | 0 | 0 |
| B-nc | B00 | 31 | 28 | 20 | 0 |
| B-nc | B10 | 32 | 32 | 16 | 0 |
| B-nc | B01 | 33 | 32 | 16 | 0 |
| B-nc | B11 | 34 | 34 | 14 | 0 |
| B-sym | B00 | 48 | 48 | 0 | 0 |
| B-sym | B10 | 48 | 48 | 0 | 0 |
| B-sym | B01 | 48 | 48 | 0 | 0 |
| B-sym | B11 | 48 | 48 | 0 | 0 |

First attainment uses the earliest recorded qualifying evaluation. Sustained
attainment is confirmed on the third consecutive qualifying evaluation.
Unattained completed runs are right-censored at 30,000 updates.
Time and compute curves use the observed common support. A group shares
training-phase wall time. The estimated FLOP proxy charges bracket and
intrinsic Adam operations separately and omits memory traffic and kernel
launch overhead. Pilot inference timings include 20 warm-ups and 100
measured batches of 256.

The measured execution used 4 independent streams on NVIDIA RTX PRO 5000 Blackwell. Median sampled host GPU utilization was 97.0%. The host CPU was 62.0% busy at the median sample.

In B-nc, the full arm used 42.7% more mean training time at the fixed exposure.

| Task | Arm | Parameters | GFLOPs | Training s | Evaluation s | Examples/s | Inference ms per 256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B-add | B00 | 5651 | 196.89 | 47.60 | 3.44 | 161416.9 | 1.002 |
| B-add | B10 | 5651 | 197.44 | 63.70 | 3.60 | 120657.2 | 1.606 |
| B-add | B01 | 5651 | 196.97 | 50.89 | 3.00 | 150993.4 | 1.117 |
| B-add | B11 | 5651 | 197.52 | 67.17 | 3.83 | 114398.8 | 1.624 |
| B-nc | B00 | 5747 | 201.72 | 46.62 | 3.17 | 164760.8 | 1.099 |
| B-nc | B10 | 5747 | 202.27 | 63.74 | 3.91 | 120578.5 | 1.612 |
| B-nc | B01 | 5747 | 201.80 | 49.72 | 3.14 | 154610.8 | 1.091 |
| B-nc | B11 | 5747 | 202.36 | 66.54 | 3.79 | 115564.9 | 1.567 |
| B-sym | B00 | 5747 | 201.72 | 46.69 | 3.11 | 164617.1 | 1.138 |
| B-sym | B10 | 5747 | 202.27 | 63.28 | 3.97 | 121432.4 | 1.926 |
| B-sym | B01 | 5747 | 201.80 | 49.66 | 3.38 | 154723.3 | 1.347 |
| B-sym | B11 | 5747 | 202.36 | 66.33 | 3.87 | 115832.0 | 1.970 |

## Mechanistic observations

The diagnostics recorded 7,934 checkpoint/split rows in
coordinate space. Jacobian arrays use the first eight panels and the
validation-ranked best, lower median and worst panels separately per cell.
The 90/35 token probes use disjoint fit and assessment IDs within the
training vocabulary. Fits for bracket alignment and central-logit prediction
use only training probes. Validation measures fit error and correlation.
These are diagnostics of representations and do not identify an algorithm.

The table gives mean validation-probe loss increases on terminal checkpoints
when bracket operations are disabled in the indicated locations. The
shape-matched frozen intervention quantifies prediction dependence after
training. The factorial contrasts concern the effect of the training
configurations.

| Task | Arm | Remove fusion | Remove residuals | Remove all |
| --- | --- | --- | --- | --- |
| B-add | B00 | 0.000 | 0.000 | 0.000 |
| B-add | B10 | 0.003 | 15.935 | 15.936 |
| B-add | B01 | 0.000 | 0.000 | 0.000 |
| B-add | B11 | -0.000 | 11.764 | 11.753 |
| B-nc | B00 | 0.000 | 0.000 | 0.000 |
| B-nc | B10 | 0.454 | 22.024 | 22.311 |
| B-nc | B01 | 0.000 | 0.000 | 0.000 |
| B-nc | B11 | 0.346 | 22.322 | 22.579 |
| B-sym | B00 | 0.000 | 0.000 | 0.000 |
| B-sym | B10 | 0.056 | 21.891 | 21.982 |
| B-sym | B01 | 0.000 | 0.000 | 0.000 |
| B-sym | B11 | 0.048 | 20.807 | 20.943 |

## Limits and archive

The primary effect averages over the specified fresh vocabulary, partition
and training seeds. It concerns these tasks, this architecture and this
training budget. The test set was generated for predictive scoring only
after the checkpoint and inventory audit. Both tested laws have a
contractible underlying manifold. A transfer result on B-sym would concern
a different synthetic bilinear target.

Close this training sweep at its prespecified boundary. The archived paired trajectories provide a basis for examining seed-dependent failures and which prediction stages rely on the bracket.

The durable archive is `/var/tmp/toroidal-ablation-phase2b-attempt2-spongn` on willbanks. The portable index is
`analysis/checkpoint-index.csv`. The `analysis/` directory contains paired
effects, attainment, probes, interventions, figures and the archive manifest.
See the [implementation record](notes/phase2/b/attempt2/IMPLEMENTATION.md)
for reproduction and export commands.
