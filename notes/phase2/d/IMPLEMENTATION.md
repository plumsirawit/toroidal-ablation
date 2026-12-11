# Branch D implementation record

This note covers the D0 implementation of
[the Branch D specification](../../../PHASE2_BRANCH_D.md). The code is in
`toroidal/phase2/d/`, the tests are in `tests/test_phase2_d.py` and the D0
config is `configs/phase2/d/d0.json`. Earlier branches are unchanged.

## Conventions

Group elements are FP64 tensors that store the factors in this order:
Euclidean coordinates, torus phases in turns (canonical representative in
`[0, 1)`), then unit quaternions `(w, x, y, z)`. Lie algebra vectors use the
orthonormal bases of the chosen metrics:

- the standard basis on `R^r`;
- the turn coordinate on `T`, with the circumference-one metric;
- the imaginary quaternions `(i, j, k)` on SU(2), with the round unit-radius
  `S^3` metric.

Increments always act on the right, `g <- g exp(v)`, so scores are
left-trivialized. Tests check the Hamilton convention `ij = k` and the bracket
`[i, j] = 2k`. They also check that `exp(pi n) = -1` stays distinct from the
identity: SU(2) is not quotiented by sign.

Network features are as follows:

- **Euclidean:** the coordinates themselves.
- **Torus:** `(cos 2 pi v, sin 2 pi v)/(2 pi)`, which has unit local
  derivative norm in turns.
- **SU(2):** the four quaternion components.

Moment checks instead use unit-scale features, with the circle pair taken
without the `1/(2 pi)` factor.

## Exact transitions and scores

**Euclidean OU.** `X_u = m X_0 + sigma xi` with `m = exp(-lambda u/2)` and
`sigma^2 = -expm1(-lambda u)`. The scaled DSM target is exactly `-xi`.

**Torus.** The forward sample is `wrap(v_0 + sqrt(t) xi)`, with `t = a_T u`.
The conditional score comes from the wrapped difference `delta`, never from
`xi`. It is evaluated as an image sum in log-sum-exp form. The number of
images keeps every omitted term below `exp(-60)` relative to the dominant
term. Tests compare it with the Fourier representation and with finite
differences.

**SU(2).** Write `r = q_0^{-1} q_u = (cos theta, n sin theta)`. The kernel with
respect to normalized Haar is the character series

    K_t(theta) = sum_j (j+1) exp(-j(j+2)t/2) sin((j+1)theta)/sin(theta).

The image form follows from the heat kernel on the unit 3-sphere with
generator `Delta` at time `s`,

    (4 pi s)^(-3/2) e^s sum_k (theta + 2 pi k)/sin(theta) exp(-(theta + 2 pi k)^2/(4 s)),

taken with respect to Riemannian volume (total volume `2 pi^2`). Generator
`Delta/2` at time `t` corresponds to `s = t/2`. Multiplying by `2 pi^2`
converts to normalized Haar, and gives

    K_t(theta) = sqrt(2 pi) e^(t/2) / (2 t^(3/2) sin theta) * sum_k (theta + 2 pi k) exp(-(theta + 2 pi k)^2/(2t)),

which agrees with the specification. The tests check this independently
against the character series, evaluated at 60 to 300 significant digits.

The left-trivialized score is `(K'/K)(theta) n`. A perturbation
`q_u exp(eta)` changes `r` to `r exp(eta)`, and the derivative of `theta` in
the interior is `n . eta`. Tests confirm this with finite differences along
the three right-invariant directions.

The kernel uses three numerically stable regimes:

1. **Character series, for `t > 1`.** It uses the Chebyshev recurrences
   `U_{j+1} = 2x U_j - U_{j-1}` and
   `U'_{j+1} = 2 U_j + 2x U'_j - U'_{j-1}` in `x = cos theta`, so there is
   no division at the endpoints. Twenty-four terms leave a tail below
   `1e-100`.
2. **Images paired as `k` and `-k`, for `t <= 1` and `theta <= pi/2`.** Here

       K = C e^(-theta^2/(2t)) (1 + E) theta/sin(theta),
       E = sum_k w_k [2 cosh b - (2 a^2/t) sinh(b)/b],

   with `a = 2 pi k`, `b = a theta/t` and `w_k = exp(-a^2/(2t))`. Writing
   `sinh(b)/b` and its derivative as series near `b = 0` removes the `1/theta`
   cancellation at the identity. The score is

       -theta/t + E'/(1+E) + (1/theta - cot theta).

3. **Images paired around `pi`, for `t <= 1` and `theta > pi/2`.** With
   `s = pi - theta`, `c_m = pi(2m+1)` and `q = 2 c_m s/t`, each pair contributes

       exp(-(c_m - s)^2/(2t)) * s * beta_m,
       beta_m = (2 c_m^2/t) phi(q) - 1 - exp(-q),
       phi(q) = -expm1(-q)/q,

   and the kernel is `C sum_m exp(...) beta_m / sinc(s)`. This form removes the
   `0/0` cancellation at the antipode. For `t <= 1` every `beta_m` is positive.
   Both limits of the score are zero, and the code reproduces them exactly.

The regimes agree to `1e-9` or better at `theta = pi/2` and to `1e-12` at
`t = 1`. Against the high-precision reference over `t` in `[0.01, 10]`, the
log-kernel relative error is at most `1.1e-11`. The score error is at most
`1.5e-7` relative, and it appears only where the score itself is about `1e-5`,
at `theta = pi - 1e-9`. That error comes from rounding the input angle.

**Radial sampling.** For each frozen time, an FP64 table stores the CDF of
`f_t = (2/pi) sin^2(theta) K_t(theta)` on 4,097 uniform nodes. Each cell is
integrated with 12-point Gauss-Legendre quadrature. Sampling inverts the
piecewise-linear CDF, which is monotone. The axis is the normalized
three-dimensional block of the matched normal draw, so it is uniform on `S^2`.

Over the whole frozen grid of 257 times:

- the integration error is at most `6e-15`;
- the CDF at the nodes agrees with the independent term-wise integral of the
  character series to `6e-15`;
- the interpolated CDF at off-node points is within `4.9e-6` of the exact CDF,
  against a tolerance of `1e-4`.

The tables do not depend on any dataset. During D0 development, the mpmath
comparison caught one bug before any training ran: a swapped placeholder in
the `1/x - cot x` helper.

## Reverse SDE and DSM

Compact factors take the step `g exp(a delta s + sqrt(a delta) xi)`. OU
factors take the step `x + delta((lambda/2) x + lambda s) + sqrt(lambda delta) xi`.
In both cases `s` is the score at the current state before the update.

The network predicts `sqrt(w) s`, with `w_R = sigma^2(u)` and `w_f = a_f u`.
The loss is the squared error against `sqrt(w)` times the exact conditional
score, summed over intrinsic coordinates and divided by `d`.

Two tests check the sign conventions and the transport:

- The OU reverse sampler with the exact Gaussian marginal score reproduces the
  law at `epsilon`, and the same sampler with the score sign flipped fails
  visibly.
- The compact reverse samplers with exact heat-kernel scores transport Haar
  back to `K_{tau + a epsilon}`.

## Determinism, streams and packets

All randomness is drawn from CPU `torch.Generator` streams in FP64 and then
moved to the device. The streams are therefore identical on every backend.

`SeedSequence(24121140).spawn(4)` provides the three training seeds and a
shared evaluation stream. Each training seed spawns separate streams for
initialization, data, time indices, corruption noise and generation. Each
evaluation sampler gets its own generator.

Training is FP32, with deterministic algorithms on, TF32 off, no AMP and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. Each packet stores:

- the model and Adam states;
- the states of all five generators;
- the history so far;
- the config hash, schedule, SU(2) table hash and source revision.

Packets are written atomically, and their SHA-256 digests are indexed in
`index.jsonl`. The replay test confirms that a run resumed partway through is
bitwise identical to an uninterrupted run, in both weights and generator
states, on CPU and on CUDA. CPU and CUDA runs agree to all printed digits but
are not claimed to be bitwise identical.

## Host and storage

The host is the NVIDIA L40S machine approved by the owner, which replaced
willbanks. The environment is `/tmp/toroidal-ablation-spongn/venv`, with
PyTorch 2.7.1+cu128. Sourcing `/tmp/toroidal-ablation-spongn/env.sh` points
every cache at `/tmp` and caps CPU math threads, because the host is shared.

All bulky artifacts (packets, banks, logs) are under
`/tmp/toroidal-ablation-spongn/phase2d/`. Only compact tables are committed
to Git.

## D1 evaluation and archives

`d1_eval.py` holds everything that runs after training, and none of it is a
training source, so editing it does not invalidate the freeze. It covers:
- the audit, which checks statuses, packet SHA-256s and indexes;
- the gated test unlock;
- held-out evaluation per run;
- paired contrasts;
- the validation-only controls;
- compact tables.

`Dataset.unlock_test` refuses unless `audit.json` reports `passed: true`.

The saved sample grids (`evaluation/*-grid.pt`) hold uint8 images in
[0, 255]. `d1_figures.py` rescales them before plotting.

Evaluator feature standardization floors the SD at 10⁻³. Two MNIST units
that are near-dead on training images are therefore unbounded on
off-manifold images. This inflates the prior-only KID (see the report) but
does not affect the primary generated-sample KID, because the diagonal terms
are excluded. A future evaluator should drop or report dimensions whose
training SD is floored, decided before the freeze.

Milestone archives are tarballs, each with a `.sha256` file, under
`/tmp/toroidal-ablation-spongn/archives/`. The owner copies them off-host
with `scp 'ribeiro:/tmp/toroidal-ablation-spongn/archives/<name>*' .`.
