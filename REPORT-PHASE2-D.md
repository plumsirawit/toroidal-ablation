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

Status: frozen 11 December 2026 at 17:29 UTC (freeze id `e571f7e8…`, training
code `e8ff030`). All 80 pipelines are running. Results will be added only
after the cohort is complete and the audit passes.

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
