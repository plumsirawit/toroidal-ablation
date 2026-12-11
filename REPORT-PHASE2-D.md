# Phase II Branch D: Lie group latent diffusion

Status (11 December 2026): **D0 completed. All three factor geometries
passed the D0 gate.** D1 is authorized by the specification and is being
prepared. D2 and D3 have not been started; they require owner approval.

D0 is an engineering gate. It establishes that the kernels, the sampler, the
score training and the replay machinery are correct. It is not evidence that
any geometry performs better on image data.

## D0 design

The three geometries are R³ (variance-preserving OU process), T³ (exact
wrapped heat kernel) and SU(2) (exact heat kernel with FP64 radial tables).
The schedule constants are as frozen in the specification: `a_T = 0.6`,
`a_Q = 10`, `lambda = 16` and `eps = 0.001`, with the quadratic 257-point time
grid. Each synthetic target is a balanced three-component mixture with the
centers given in the specification. [The implementation record](notes/phase2/d/IMPLEMENTATION.md)
describes the numerical methods.

Per geometry, three seeds were drawn from `SeedSequence(24121140)`. Each run
used 10,000 FP32 Adam updates with batch size 256, learning rate 0.001, no
weight decay, and a width-128 residual MLP with four blocks. Parameter counts
were 141,187 (R³), 141,571 (T³) and 141,315 (SU(2)); they differ only in the
input feature width. The fixed evaluation banks contain 20,000 points each and never
supplied gradients. The nine runs and three oracle evaluations ran on one
NVIDIA L40S, shared with another user's job. Each run took 89–105 s of
training for R³ and T³ and about 357 s for SU(2).

## Correctness tests

All 17 tests pass; see [the transcript](results/phase2/d/d0/correctness.log).

| Check | Result |
|---|---|
| Quaternion axioms, `ij = k`, `[i,j] = 2k`, exp subgroup and unit speed, `q ≠ -q` | pass |
| SU(2) log-kernel against a 60–300-digit reference, `t` in [0.01, 10] | relative error ≤ 1.1e-11 |
| SU(2) score against the reference and finite differences along right-invariant directions | within `1e-4 + 1e-3·abs(target)` |
| Endpoint scores at θ = 0 and π | exactly 0 |
| Radial table integration error, whole grid (257 times) | ≤ 6.2e-15 |
| Radial table against the analytic character-series CDF, at nodes and off nodes | 6e-15 at nodes and 4.9e-6 off nodes (tolerance 1e-4) |
| Heat-law character moments, `u` in {0.001, 0.01, 0.1, 0.5, 1}, 20k draws | within max(5 SE, 0.005) |
| Radial KS distance | below 0.02 |
| SU(2) semigroup, small-increment random walk, uniform axis | pass |
| Torus image sum against Fourier series and finite differences; integer-shift invariance | pass |
| OU reverse-drift sign (the flipped sign fails visibly); compact reverse transport to `K_{τ+aε}` | pass |
| Exact resume of weights and all five RNG streams, CPU and CUDA | bitwise identical |

Terminal prior bounds at u = 1:

| Geometry | Bound | Value |
|---|---|---:|
| T³ | total-variation bound | 4.3e-5 |
| SU(2) | total-variation bound | 1.2e-6 |
| T¹² (D1) | total-variation bound | 1.7e-4 |
| SU(2)⁴ (D1) | total-variation bound | 4.9e-6 |
| OU | conditional KL per dimension | far below 1e-3 for standardized codes |

All are below the 1e-3 threshold.

## Gate results

MMD² is unbiased and uses invariant features with averaged Gaussian RBF
kernels. Moments are feature means and second moments, with tolerance
max(5 SE, 0.02). Full tables: [oracle](results/phase2/d/d0/oracle.csv),
[learned](results/phase2/d/d0/learned.csv) and the
[gate decision](results/phase2/d/d0/gate.json).

| Geometry | Real-vs-real MMD² floor | Oracle MMD², 256 / 512 NFE | Oracle moments | Learned score improvement over zero (seeds) | Learned MMD², 256 NFE (seeds) | Gate |
|---|---:|---:|---|---|---|---|
| R³ | 2.1e-6 | 2.5e-5 / -2.2e-5 | pass | 0.993, 0.993, 0.996 | 0.0052, 0.0020, 0.0021 | **pass** |
| T³ | -5.8e-6 | 8.7e-6 / 1.5e-5 | pass | 0.932, 0.931, 0.925 | 0.0040, 0.0022, 0.0045 | **pass** |
| SU(2) | 3.2e-5 | -1.5e-5 / 1.2e-5 | pass | 0.956, 0.941, 0.943 | 0.0006, 0.0007, 0.0012 | **pass** |

The gate requires the following:

- The oracle sampler has MMD² ≤ 0.01 and passes moments at 256 or 512 NFE.
- In at least two of three seeds, the learned score improves on zero
  prediction by at least 25% and has MMD² ≤ 0.05 at 256 NFE.

Every seed of every geometry met both learned criteria.

## How strong the gate is

MMD² thresholds are hard to read without a reference point. As a diagnostic
that is not a gate input, I scored three deliberately wrong samplers with the
same metric:

| Geometry | Prior without diffusion | Oracle with flipped score sign | Oracle with 8 steps |
|---|---:|---:|---:|
| R³ | 0.089 | 0.608 | 0.017 |
| T³ | 0.071 | 0.172 | 0.011 |
| SU(2) | 0.101 | 0.654 | 0.008 |

All three fail the moment check. So the learned threshold of 0.05 sits just
below pure noise, while the oracle threshold of 0.01 would admit a crude
8-step sampler on SU(2). The moment check is what separates near-misses.
The learned samplers' MMD² values, 0.0006–0.005, are well below the 8-step
oracle's.

The learned samplers **do not pass the strict moment tolerance** on R³ and
T³. Their largest error is 1.7–4.5 times the tolerance. On SU(2) they are
borderline, at 0.8–1.5 times. The gate does not require this check, but the
failures are recorded. For seed 0, the largest error is in a mean, not a
second moment:

- On R³, the mean of the first coordinate is off by 0.16 (19 SE). That is a
  shift of roughly 8% of the mass between the components at x = −1 and
  x = +1.
- On T³, a circle-feature mean is off by 0.11.

The learned scores therefore reproduce the component shapes but slightly
misweight the mixture components after 10,000 updates. This is a known
failure mode of score-based samplers. It matters for D1 because mode
weighting affects KID. The specification allows a 20,000-update diagnostic
only for a failed learned fit, so it was not run.

## Deviations and notes

- **Code changed after launch.** The run manifest records source revision
  `5e95ea6`. Two functions were added after launch, `report()` and the
  calibration diagnostic `discrimination()`. Neither changes training, the
  evaluation banks or the gate computation.
- **Synthetic moment features.** The specification leaves "scaled moments"
  unspecified. D0 uses unit-scale invariant features: R coordinates, the
  circle pair (cos, sin) and quaternion components. The MMD bandwidth is the
  median distance among 4,000 data-law samples, which are separate from the
  evaluation banks.
- **Storage.** Following the owner's local policy, all packets, banks and logs
  are in `/tmp/toroidal-ablation-spongn/phase2d/d0` (65 MB, 45 hashed packets,
  indexed in [checkpoint-index.txt](results/phase2/d/d0/checkpoint-index.txt)).
  `PHASE2.md` asks for durable storage, "not only /tmp". This conflict has been
  raised with the owner; `/tmp` can be cleared on reboot.

## Reproduce D0

```bash
source /tmp/toroidal-ablation-spongn/env.sh
python=$TOROIDAL_PYTHON
"$python" -m unittest -v tests.test_phase2_d
root=/tmp/toroidal-ablation-spongn/phase2d/d0
OMP_NUM_THREADS=4 bash scripts/run_phase2_d0.sh "$root" cuda   # oracle + 9 learned runs
for g in R3 T3 Q3; do "$python" -m toroidal.phase2.d d0-discrimination --root "$root" --geometry $g; done
"$python" -m toroidal.phase2.d d0-report --root "$root" --output results/phase2/d/d0
```

# D1: learned-latent image diffusion

Status: **complete.** The study was frozen on 11 December 2026 at 17:29 UTC
(freeze id `e571f7e8…`, training code `e8ff030`). All 80 pipelines resolved by
20:27 UTC with no failures, and the packet audit passed. The test set was
unlocked only after that.

**Headline.** No non-Euclidean latent geometry beats the Euclidean R¹² baseline
on either dataset.

- On the primary endpoint (terminal checkpoints, 128 NFE), every one of the 8
  mean paired KID gains is negative.
- Four contrasts are labelled *harm supported*: MNIST M08, T12 and Q12, and
  Fashion-MNIST M04.
- One is labelled *practical gain excluded*: Fashion-MNIST T12.
- Three are *inconclusive*: MNIST M04, and Fashion-MNIST M08 and Q12. Their
  intervals reach above the threshold, but their means are still negative.
- No contrast reaches *practical gain supported*.

The secondary validation-selected endpoint points the same way: 8 negative
means and 5 *harm supported*. By the specification's closing rule, D1 gives no
basis for a confirmatory follow-up of any candidate geometry. D2 remains gated
on the owner's review.

## Design as frozen

The study pairs 2 datasets (MNIST, Fashion-MNIST) with 5 geometries at d = 12
and 8 paired seeds, for 80 end-to-end pipelines:

| ID | Group | Feature width | Autoencoder parameters (encoder + decoder) | Score width | Score parameters |
|---|---|---:|---:|---:|---:|
| E12 | R¹² | 12 | 436,460 + 439,521 | 256 | 549,132 |
| M04 | R⁸ × T⁴ | 16 | 436,460 + 440,033 | 256 | 550,156 |
| M08 | R⁴ × T⁸ | 20 | 436,460 + 440,545 | 256 | 551,180 |
| T12 | T¹² | 24 | 436,460 + 441,057 | 255 | 548,007 |
| Q12 | SU(2)⁴ | 16 | 436,460 + 440,033 | 256 | 550,156 |

All autoencoders are within 0.18% of E12, so the decoder-width rule
(triggered above 5%) did not apply. The score widths follow the
nearest-parameter-count rule; only T12 changes, to 255.

Q12 was predeclared eligible before any D1 training, because the SU(2)
factor passed D0.

Each seed cell shares named streams across the five geometries. These cover
initialization (per layer, so identically shaped layers start identical),
autoencoder and score minibatch order, time indices, corruption noise, and
validation and test generation. Every arm draws four uniforms per example, so
all arms consume the corruption stream in step. The pilot used the
independent seed 8.

**Data.** The official IDX files match their published MD5s. Each training
set is split once into 55,000 / 5,000 by a stratified permutation from
`SeedSequence(24121141)`. A stratified 5,000-image test subset is fixed by
index. The test set is locked in code until the audit passes.

**Evaluators.** One classifier per dataset is trained on training images
only and frozen with its SHA-256 hash:

| Dataset | Validation accuracy | Gate | Selected update | Validation ECE |
|---|---:|---:|---:|---:|
| MNIST | 99.08% | 97% | 3,500 | 0.007 |
| Fashion-MNIST | 92.52% | 85% | 9,000 | 0.048 |

**Feature standardization.** Of the 128 standardized features, 36 (MNIST) and
35 (Fashion-MNIST) have a training SD below the 10⁻³ floor. All of the
Fashion-MNIST units and 34 of the MNIST units are exactly dead on training
images. The other two MNIST units can reach a standardized value of about 86
on uniform-noise images. Every KID evaluation therefore records feature
outliers. In the pilot, the largest floored-dimension value on generated
images was 8.3.

## Pre-freeze calibration

**KID scale.** Real-vs-real KID uses training images against validation
images, with the same estimators as the main analysis (6 replicates):

| Dataset | 10×500 estimator: mean | 10×500 estimator: SD | 4×256 estimator: mean | 4×256 estimator: SD |
|---|---:|---:|---:|---:|
| MNIST | 0.0018 | 0.0048 | 0.0011 | 0.0054 |
| Fashion-MNIST | -0.0060 | 0.0127 | -0.0049 | 0.0167 |

The practical threshold δ_KID = 0.005 was kept, but Monte Carlo noise alone
makes it hard to reach. With two replicates per seed and eight seeds, the
Bonferroni half-widths from estimator noise are about 0.007 (MNIST) and
0.018 (Fashion-MNIST). The owner was told this before the freeze.

**Pilot.** The pilot ran 500 autoencoder and 1,000 score updates per cell, on
train and validation data only. All 10 cells completed. Pilot validation KID
was 0.27–0.66, and every prior gate passed: the OU conditional KL was about
3 × 10⁻⁷ per dimension, and the compact total-variation bounds were at most
1.7 × 10⁻⁴. The projected cost of the main cohort is 26 CPU process-hours.

## Deviation: CPU execution

The host's only GPU, an L40S, was taken by another user's job, which grew
from 31 GB to 43.2 GB of the card's 46 GB. The first GPU pilot attempt
failed with out-of-memory errors while loading data, before any training;
those logs are preserved. The other job was left alone, and its remaining
memory was not used, because doing so could have caused it to fail.

D1 was therefore frozen with `device=cpu` and runs 10 pipelines at a time
with 4 threads each. This keeps one consistent backend for all arms. It
departs from the specification's wording, "one approved accelerator". CPU use
was approved by the owner. Compute is reported in CPU process-hours.

## Results

All 80 runs are reported. None failed, so there was no failure accounting and
no complete-pair sensitivity analysis to do. The figures are generated from the
compact tables in `results/phase2/d/d1/` by `python -m
toroidal.phase2.d.d1_figures`.

### Primary: paired KID gains over R¹²

Gain is defined as KID(E12) − KID(candidate), so a positive gain means the
candidate is better. The practical threshold is δ_KID = 0.005. Intervals are
Bonferroni-simultaneous 95% paired Student intervals over the frozen family of
8 contrasts per endpoint. The seed-bootstrap column is a sensitivity analysis:
it uses 20,000 resamples of whole seeds with the frozen seed 24121146.

| Endpoint | Dataset | Candidate | Mean gain | SD | Simultaneous 95% | Seed-bootstrap simultaneous 95% | Outcome |
|---|---|---|---:|---:|---|---|---|
| terminal (primary) | MNIST | M04 | -0.0122 | 0.0130 | [-0.0299, +0.0054] | [-0.0237, -0.0012] | inconclusive |
| terminal (primary) | MNIST | M08 | -0.0179 | 0.0108 | [-0.0326, -0.0032] | [-0.0277, -0.0091] | harm supported |
| terminal (primary) | MNIST | T12 | -0.0207 | 0.0129 | [-0.0383, -0.0031] | [-0.0317, -0.0089] | harm supported |
| terminal (primary) | MNIST | Q12 | -0.0146 | 0.0072 | [-0.0244, -0.0047] | [-0.0208, -0.0081] | harm supported |
| terminal (primary) | Fashion-MNIST | M04 | -0.0277 | 0.0124 | [-0.0446, -0.0109] | [-0.0394, -0.0178] | harm supported |
| terminal (primary) | Fashion-MNIST | M08 | -0.0032 | 0.0145 | [-0.0230, +0.0165] | [-0.0155, +0.0108] | inconclusive |
| terminal (primary) | Fashion-MNIST | T12 | -0.0130 | 0.0107 | [-0.0276, +0.0016] | [-0.0224, -0.0038] | practical gain excluded |
| terminal (primary) | Fashion-MNIST | Q12 | -0.0080 | 0.0120 | [-0.0243, +0.0084] | [-0.0182, +0.0028] | inconclusive |
| validation-selected | MNIST | M04 | -0.0112 | 0.0099 | [-0.0248, +0.0023] | [-0.0195, -0.0020] | practical gain excluded |
| validation-selected | MNIST | M08 | -0.0175 | 0.0136 | [-0.0360, +0.0010] | [-0.0317, -0.0070] | practical gain excluded |
| validation-selected | MNIST | T12 | -0.0210 | 0.0099 | [-0.0345, -0.0076] | [-0.0296, -0.0125] | harm supported |
| validation-selected | MNIST | Q12 | -0.0137 | 0.0072 | [-0.0236, -0.0039] | [-0.0204, -0.0075] | harm supported |
| validation-selected | Fashion-MNIST | M04 | -0.0269 | 0.0163 | [-0.0491, -0.0047] | [-0.0406, -0.0118] | harm supported |
| validation-selected | Fashion-MNIST | M08 | -0.0114 | 0.0136 | [-0.0299, +0.0071] | [-0.0251, -0.0021] | inconclusive |
| validation-selected | Fashion-MNIST | T12 | -0.0181 | 0.0080 | [-0.0290, -0.0071] | [-0.0264, -0.0124] | harm supported |
| validation-selected | Fashion-MNIST | Q12 | -0.0153 | 0.0094 | [-0.0280, -0.0025] | [-0.0230, -0.0068] | harm supported |

![Paired KID gains](results/phase2/d/d1/kid-gains.png)

Per-seed gains, medians and pointwise intervals are in
`results/phase2/d/d1/contrasts.csv`. Each seed's KID is the mean of two
independent generation replicates of 5,000 images. The raw replicate values
are in `per_run.csv`.

### Per-arm outcomes (secondary, exploratory)

| Dataset | Arm | Terminal KID (mean ± SD over 8 seeds) | Selected-endpoint KID | Fréchet (features) | Precision | Recall | Recon PSNR (dB) | Recon KID | Score training (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST | E12 R¹² | 0.0444 ± 0.0073 | 0.0441 | 3.00 | 0.841 | 0.788 | 21.16 | -0.0222 | 388 |
| MNIST | M04 R⁸×T⁴ | 0.0566 ± 0.0088 | 0.0553 | 3.91 | 0.865 | 0.671 | 19.82 | -0.0130 | 412 |
| MNIST | M08 R⁴×T⁸ | 0.0623 ± 0.0087 | 0.0616 | 5.07 | 0.819 | 0.740 | 20.56 | -0.0163 | 437 |
| MNIST | T12 T¹² | 0.0651 ± 0.0088 | 0.0651 | 5.11 | 0.761 | 0.794 | 20.72 | -0.0168 | 455 |
| MNIST | Q12 SU(2)⁴ | 0.0590 ± 0.0043 | 0.0578 | 5.32 | 0.757 | 0.817 | 21.22 | -0.0215 | 867 |
| Fashion-MNIST | E12 R¹² | 0.1316 ± 0.0142 | 0.1215 | 14.29 | 0.920 | 0.277 | 20.20 | 0.0936 | 387 |
| Fashion-MNIST | M04 R⁸×T⁴ | 0.1594 ± 0.0100 | 0.1485 | 17.21 | 0.942 | 0.196 | 19.44 | 0.1186 | 403 |
| Fashion-MNIST | M08 R⁴×T⁸ | 0.1349 ± 0.0171 | 0.1329 | 14.66 | 0.916 | 0.257 | 19.93 | 0.1098 | 430 |
| Fashion-MNIST | T12 T¹² | 0.1446 ± 0.0117 | 0.1396 | 15.95 | 0.865 | 0.298 | 19.83 | 0.1228 | 453 |
| Fashion-MNIST | Q12 SU(2)⁴ | 0.1396 ± 0.0085 | 0.1368 | 15.21 | 0.859 | 0.331 | 20.20 | 0.0958 | 655 |

The Fréchet distance and k = 3 precision/recall use the frozen evaluator's
standardized 128-d features. The Fréchet distance is not an official FID.
Reconstruction metrics compare test images with their reconstructions through
the terminal autoencoder. Every arm covers all 10 classes.

![Uncurated samples](results/phase2/d/d1/samples-seed0.png)

### Reading the results

- **Reconstruction does not fully explain the gaps.** On MNIST, Q12 matches
  E12's reconstruction (21.2 dB PSNR, reconstruction KID ≈ −0.02) yet generates
  measurably worse samples (gain −0.015, *harm supported*). Under §5 this
  suggests, but does not prove, a cost from the diffusion and score stage on
  SU(2)⁴. M04's lower reconstruction PSNR (about 1.3 dB below E12 on MNIST and
  0.8 dB on Fashion) makes its deficit an end-to-end pipeline result.
- **Fashion-MNIST is limited by reconstruction for every arm.**
  Reconstructions alone already score a KID of 0.094–0.123, against 0.13–0.16
  for generated samples. The latent model adds comparatively little error, so
  this benchmark discriminates between geometries less sharply than MNIST.
- **Precision and recall trade off across geometries.** The compact arms (T12,
  Q12) have lower precision and higher or equal recall than E12. This is
  consistent with a uniform compact prior spreading mass into low-density
  decoder regions. It is a hypothesis, not a tested mechanism.
- **Cost.** At equal updates and NFE, the SU(2) score training costs about
  2.2× the E12 wall time on this CPU backend (867 s versus 388 s on MNIST). It
  spends this on kernel and table evaluation, because the network sizes are
  matched. Generating 5,000 images takes 5.0–6.6 s for every arm. Since no
  candidate wins at equal updates, a runtime-matched comparison would not
  change any conclusion.

### Validation-only controls

**Sampling sensitivity.** This covers the first two seeds per cell, using
1,024 images and the 4×256 estimator; see `sensitivity.csv`. Validation KID
changes non-monotonically and only within estimator noise between 64, 128, 256
and 512 NFE. That noise has an SD of about 0.005 on MNIST and 0.017 on
Fashion-MNIST. The frozen 128 NFE is not a binding choice for any arm.

**Chart-cut coordinate control.** This covers 12 score runs; see
`chart_control.csv`. The same frozen codes and decoder are used. Torus
coordinates are cut to the representative interval [−0.5, 0.5) and modelled
with a Euclidean OU score. Across the 12 runs, validation KID differs from the
intrinsic torus pipeline by −0.016 to +0.013, with no consistent sign. That is
within estimator noise. Training codes within 0.05 of the cut make up 1.7–10%,
and 0.5–4% of generated torus coordinates land outside the chart before
wrapping. With these codes and decoders, intrinsic torus noise and a chart-cut
Euclidean noise are therefore not distinguishable at validation. This control
is chart-dependent and is not a topology-free equivalent model.

**Capacity diagnostic.** Not triggered. All 16 E12 autoencoders end with
terminal validation PSNR above the predeclared thresholds: 21.1–21.2 dB on
MNIST (threshold 20) and 20.2–20.3 dB on Fashion-MNIST (threshold 17).

### Diagnostics and caveats

- **Prior-only decoding.** Decoding the terminal prior without diffusion gives
  a KID far above that of generated samples for every arm, as it should. On
  MNIST, though, the prior-only value is extreme for T12 (median about 6,900)
  and Q12 (median about 160).
  - Cause: the 2 near-dead MNIST evaluator units disclosed before the freeze.
    Uniform-prior codes decode to off-manifold images that push these
    floor-standardized features to about 400. The cubic kernel then amplifies
    any pair of such images in the same block.
  - This is an artifact of the evaluator's feature normalization, not a
    sampler failure.
  - The primary generated samples are not affected in the same way. At most 9
    of the 80,000 generated images per arm exceed a standardized value of 10
    in a floored dimension. Such an image only inflates its block when paired
    with another outlier in the same block, because diagonal terms are
    excluded.
- **Negative reconstruction KID on MNIST** (about −0.013 to −0.022). This is
  a legitimate unbiased estimate and was not clipped. It is a few
  estimator-noise SDs below zero, so reconstructions are statistically very
  close to real test images in this feature space.
- **Power.** As disclosed before the freeze, δ = 0.005 is at or below the
  noise floor of the estimator. Simultaneous half-widths are about 0.01–0.02.
  The inconclusive cells therefore do not show equivalence. They are simply
  not resolved at this seed count.
- **Scope.** D1 compares complete pipelines at d = 12 on two small grayscale
  datasets, with one autoencoder architecture and fixed schedules. It tests
  neither spatial latents nor conditioning. A null or negative result here does
  not refute the wider hypothesis. Equally, nothing here supports it.

### Compute and reproducibility

Training used 27.9 CPU process-hours across the 80 pipelines. The controls
and held-out evaluation took about 3 more process-hours, and the pilot under
0.2. That is well within the 72-hour ceiling. All work ran at nice 19. The
main cohort used 10 × 4 threads, and the later stages used at most 16 threads
on the shared host. No GPU was used.

To reproduce, run these from the repository root after sourcing the
environment:

```
python -m toroidal.phase2.d d1-audit    --root $ROOT
python -m toroidal.phase2.d d1-evaluate --root $ROOT [--dataset D --run-id ID]
python -m toroidal.phase2.d d1-control  --root $ROOT --kind chart|sensitivity --run-id ID
python -m toroidal.phase2.d d1-tables   --root $ROOT --output results/phase2/d/d1
```

`ROOT` is `/tmp/toroidal-ablation-spongn/phase2d/d1`. The checkpoints, sample
banks and evaluators live there, outside Git, and are archived as
tarballs under `/tmp/toroidal-ablation-spongn/archives/` for copying off-host.
