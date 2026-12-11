# Phase II — Branch D: Lie Group Latent Diffusion Hypothesis (LGLDH)

**Implementation and experimental protocol for Codex**  
Status: proposed protocol, 11 December 2026. Read together with `PHASE2.md`.  
This file is a new branch specification, not a revision of the Phase I or Branch B results.

## 0. Authority, scope, and scientific motivation

Implement a score-based latent diffusion model on finite-dimensional Lie groups and investigate whether the resulting generative model outperforms a dimension-matched Euclidean latent diffusion baseline under controlled resource budgets.

Use the **right-multiplication convention** throughout: a tangent increment expressed in the fixed Lie algebra at the identity is applied as `g <- g exp_G(v)`. This corresponds to left trivialization of the tangent space, not right trivialization. Prioritize compact connected groups with bi-invariant metrics, together with the additive Euclidean group and direct products with Euclidean factors. Do not require contractibility, simple connectedness, or a global logarithm. Do not add Heisenberg diffusion, noncompact nonabelian groups, momentum diffusion, learned diffusion metrics, or homotopy-class search to the initial sweep.

Phase I found no consistent benefit of mixed toroidal residual MLPs on arithmetic. Branch B demonstrated viable Heisenberg computation and intrinsic Adam, but its promising first noncommutative-arithmetic comparison did not convincingly replicate in Attempt 2. Do not describe these as positive performance results. Branch D tests a different mechanism: the geometry of the stochastic transport itself, rather than the geometry of a deterministic residual processor. It is not a rescue experiment that must produce a positive result.

### D-stage authorization

| Stage | Goal | Authorization |
|---|---|---|
| D0 | Mathematical implementation and synthetic distribution checks | Implement and execute first. |
| D1 | Small learned-latent image diffusion, MNIST and Fashion-MNIST | Execute after D0 correctness and resource gates pass. |
| D2 | Spatial latent, class-conditional CIFAR-10 generation | Specify and prepare only; launch after explicit project-owner approval and D1 review. |
| D3 | Small text-conditioned latent diffusion | Specify and prepare only; launch after explicit project-owner approval and D2 review. |

The project owner may authorize later stages independently after reviewing the results. A positive performance finding is not required for mathematical correctness, nor does passing a correctness gate authorize unlimited scaling. Do not launch A/B/C from this file. Preserve earlier branches, specs, results, and training commands. If the existing `PHASE2.md` only enumerates A–C, add a small documented cross-reference to this new Branch D upon implementation; preserve the older conclusions and do not rewrite their evidence. Branch D's explicit generative endpoints supersede the charter's arithmetic-specific cross-entropy endpoint.

No cloud spending, new reservations, transfers to external services, or use of restricted hardware without owner/administrator authorization. Inspect the actual environment; do not assume the previously used Blackwell host is approved. Use a dedicated branch such as `phase2d`, not `main` or `phase2b` without owner direction.

## 1. Hypothesis and estimands

Let X denote the common observation space, C optional conditioning (class labels or captions), G a Lie group of intrinsic dimension d, and μ the data distribution. Train an image encoder Eψ:X→G (or G^N), image decoder Dω:G→X, and a time-dependent score network. For generation sample a terminal noise variable from ν_G, apply the learned stochastic reverse process, and decode. Let the resulting conditional output law be μ̂_G(.|c).

Define R_diff(G; task, architecture, B) = E[Q(μ, μ̂_G)], where the expectation is over the predeclared training and sampling seeds and Q is a common-output-space discrepancy (lower is better). B specifies a finite training and sampling budget. The **LGLDH** is an instance of LGLRH: for a specified task and comparable model family and budget, there may exist G with dim G=d such that

    R_diff(G) < R_diff(R^d).

This is not a universal claim about manifolds or tasks. An empirical result must name the dataset, latent size, group metric, encoder, decoder, forward law, score objective, architecture, noise schedule, numerical solver, seed distribution and resource budget.

Primary D1 contrast: end-to-end learned latent pipelines, comparing output distributions after fixed training exposure and fixed denoising-network evaluations (NFE). Secondary: reconstruction, generation diversity, time/FLOP matched curves, prior mismatch, and sampling sensitivity. D0 is an engineering gate, not evidence of superiority on image data. D2 and D3 will use the same logic with task-appropriate conditioning metrics.

Do not compare raw score-MSE across geometries as the primary outcome. The targets, metric scales and time schedules differ. Do not conflate the effect of a geometry-specific autoencoder with the effect of its diffusion process. A dimension match is not a match of storage size, parameter count, effective information capacity, or runtime.

## 2. Mathematical specification

### 2.1 Groups, metrics, and storage

Implement a factorized group interface:

    intrinsic_dim, storage_dim, feature_dim
    identity(), multiply(g,h), inverse(g), exp(v)
    haar_sample(shape), invariant_features(g)
    forward_sample(g0,u,rng), conditional_score(g0,gu,u)
    reverse_step(g,u,du,score,rng)
    validate(g)

Use `T=R/Z` with coordinate in turns and circumference-one metric, as in Phase I. Use SU(2) as the unit quaternions with the round unit-radius S³ metric; identify the Lie algebra with R³ using the orthonormal imaginary-quaternion basis. Its bracket is twice the cross product with the standard quaternion convention. Do not substitute the SO(3) metric, identify q with -q, or use SO(3) rotation angles in SU(2) formulas. Products have orthogonal product metrics. The Euclidean factors use the usual metric in their standardized diffusion coordinates.

| Factor | Intrinsic dimension | Storage | Network features |
|---|---:|---|---|
| R^r | r | r real coordinates | same r coordinates |
| T^k | k | k phase coordinates, wrapped or lifted | (cos 2πv, sin 2πv)/(2π), per coordinate |
| SU(2) | 3 | unit quaternion (w,x,y,z) | four quaternion components |

The circle feature map has unit local derivative norm in turn coordinates; the quaternion embedding has unit local derivative norm for the chosen round metric. These local conventions do not imply identical global volume, diameter, mixing time or information capacity. Record metric scales and feature scales in the manifest. For the score network a vector of d Lie algebra components is output regardless of feature width.

For a quaternion `q=(w,v)` and `r=(a,b)`,

    q*r = (wa-v·b, wb+av+v×b)
    q^-1 = (w,-v)
    exp(η) = (cos ||η||, sinc(||η||) η), sinc(r)=sin(r)/r.

Implement stable zero limits. Normalize small floating-point norm drift after multiplication; record maximum correction and fail if substantial corrections are necessary. Haar sampling: normalize four independent standard normal coordinates (resample the measure-zero invalid vector). For T^k use independent uniform phases. No global quaternion logarithm is needed. Do not feed a branch-cut angle into a score network as its sole feature. The encoder may output Lie algebra coordinates and apply the exponential; those are network activations, not persistent group parameters.

### 2.2 Time and Brownian dynamics

Use normalized time u∈[0,1]. On compact factors the forward process is the heat diffusion with generator `(a/2) Δ_G` in normalized time (Δ has nonpositive eigenvalues). Its Brownian time is t=a u. The infinitesimal simulation step is

    g_(u+δ) = g_u exp_G(sqrt(a δ) ξ),    ξ ~ N(0,I_dim).

For a bi-invariant metric the left-invariant orthonormal fields give the Laplace–Beltrami operator as the sum of squares. The above is a consistent small-step geometric random walk. For nonabelian G a single `exp(sqrt(t) ξ)` is **not** the exact finite-time heat-kernel sample. Use exact or validated numerical transition kernels in training, rather than treating a wrapped algebra Gaussian as the nonabelian heat kernel.

Frozen initial schedule constants:

- Torus Brownian rate a_T=0.6 (in squared turns per normalized time).
- SU(2) Brownian rate a_Q=10 (in squared round-sphere length units per normalized time).
- Euclidean OU rate λ=16 in normalized time.
- Minimum training/sampling time ε=0.001.
- Main time grid u_j=ε+(1-ε)(j/256)^2, j=0,...,256. Sample training time indices uniformly from this grid; at generation traverse it backwards. Time is provided explicitly to the network. A 128-step sampler uses every second point, with the same endpoints; a 512-step sensitivity sampler uses the refined grid. In D1 primary sampling uses 128 steps. Use the 256-step grid in D0 for correctness checks.

These are engineering defaults chosen to provide strong terminal mixing, not optimized schedules or equal physical noise scales. Each factor retains its own schedule on the shared normalized time; do not multiply all components by one geometry-independent scalar. If D0 detects a numerical or terminal-prior issue, fix and document it before the D1 freeze. Any schedule changes must be based only on correctness and validation, with the reason and old/new constants preserved; do not adjust schedules after held-out results.

### 2.3 Exact Euclidean baseline: variance-preserving OU diffusion

Pure additive Brownian motion on R^r has no stationary probability distribution. To provide a strong generative baseline, use

    dX_u = -(λ/2) X_u du + sqrt(λ) dW_u.

With m(u)=exp(-λu/2) and σ²(u)=1-exp(-λu),

    X_u = m(u) X_0 + σ(u) ξ,
    c_R(X_u,X_0,u) = -(X_u-m(u)X_0)/σ²(u) = -ξ/σ(u).

This is an exact forward sample and conditional score. The terminal reference is N(0,I_r); at u=1 the conditional kernel is close to, not identical to, that reference. For the learned latent datasets, standardize each Euclidean coordinate using mean and population SD on **training codes only**, with SD floor 10^-3; store and freeze both transformations, and invert before decoding. Record any floored or collapsed coordinates. For D0 choose explicitly specified distributions and use their original coordinates, not training-set rescaling.

Check the average conditional KL to the reference:

    KL(N(m x0, σ²I) || N(0,I))
       = 0.5 [m² ||x0||² + r (σ²-1-log σ²)].

Its expectation bounds the marginal KL by convexity. Report the training and validation mean and maximum; D1 gate requires average conditional KL ≤ 10^-3 per Euclidean factor dimension. This threshold applies to the chosen prior, not to generated image quality.

### 2.4 Exact torus kernel and score

For v0∈T, draw vu=[v0+sqrt(t) ξ]. Set δ=vu-v0 modulo one in [-1/2,1/2); the heat kernel density with respect to normalized Haar is

    K_t(δ) = (2πt)^(-1/2) sum_(n∈Z) exp(-(δ+n)^2/(2t))
           = 1+2 sum_(n≥1) exp(-2π² n² t) cos(2πnδ).

Its conditional score in the fixed tangent coordinate is

    c_T = ∂δ log K_t(δ)
        = -(1/t) [sum_n (δ+n) exp(-(δ+n)^2/(2t))]
                 / [sum_n exp(-(δ+n)^2/(2t))].

Use stabilized log-sum-exp and controlled truncation for small t, and a Fourier expansion for larger t if convenient. Termination must bound the tails of the kernel and its derivative; test overlap of both representations. For products, sample independently by factor and concatenate scores. Never train against an unwrapped noise increment as though it were the uniquely identifiable noise on the torus. The exact conditional-score target integrates over windings.

Terminal prior is independent uniform on all phases. Uniformity bound from Fourier series: `sup|K_t-1| ≤ 2 Σ_(n≥1) exp(-2π²n²t)`. For a product, bound total variation by the sum of factor TV bounds. Compute and record the bound at u=1; require total bound ≤ 10^-3 for every D1 latent geometry. Check that the bound holds for the full spatial product before D2/D3, not just for one factor.

### 2.5 SU(2) heat kernel and score (nonabelian implementation)

For q0,qu∈SU(2), relative quaternion `r=q0^-1 qu=(cos θ, n sin θ)` where θ∈[0,π] and n∈S². The kernel is central (class function) with respect to normalized Haar. With the round unit S³ metric and generator Δ/2,

    K_t(θ) = sum_(j=0)^∞ (j+1) exp[-j(j+2)t/2]
                         sin((j+1)θ)/sin θ.

The radial Haar law is `(2/π) sin²θ dθ`; the axis is uniform on S² independently of θ. The finite-time heat increment sample is generated by sampling θ from density

    f_t(θ) = (2/π) sin²θ K_t(θ)

and a uniform axis n, then returning `qu=q0*(cos θ, n sin θ)`. This is exact in mathematical form; numerical inversion of the CDF is an approximation and must be validated. On the chosen basis,

    c_Q(q0,qu,u) = (K'_t(θ)/K_t(θ)) n.

This is the left-trivialized gradient: a perturbation `qu exp(η)` induces `r exp(η)`, and the derivative of θ at interior angles is `n·η`. At θ=0 or π use the smooth limiting score (zero at the endpoints for t>0); use stable atan2(||v||,w) and safe handling of tiny axes.

Implementation requirements:

1. Use the character series (and its analytic derivative) with controlled absolute truncation error at moderate/large t. `|sin((j+1)θ)/sin θ|≤j+1`; use the limiting character at endpoints. Check derivative truncation as well. At small t or near the antipode, character sums may suffer severe cancellation; implement a Poisson/image-sum representation or a high-precision reference with stable signed-log evaluation. Never silently floor a materially negative kernel or invent a score at a cancellation point.
2. A useful image representation, derived from Poisson summation, is

       K_t(θ) = sqrt(2π) exp(t/2) / (2 t^(3/2) sin θ)
                * Σ_(k∈Z) (θ+2πk) exp(-(θ+2πk)^2/(2t)).

   Use endpoint limits, signed stable summation and the derivative of the same expression. Verify the normalization, the factor of 1/2 in the generator and agreement with the character series independently; do not blindly trust this expression or reuse an incompatible metric normalization.
3. Precompute FP64 radial CDF and score tables for the frozen time grid (initial 4097 radial nodes, refine as needed). Store version, grid, truncation, error bounds, precision and hashes. Use monotone CDF inversion with interpolation; compare against independent high-precision quadrature and a doubled grid. Scores may be evaluated analytically at sampled points or interpolated with validated error. Do not differentiate a discontinuous CDF-bin index. Tables must not depend on the learned dataset. A 512-step sensitivity sampler needs score-network time inputs, not new training targets, unless training is separately authorized.
4. Sample at least 20,000 independent increments at each D0 test time. Compare radial CDF and first two nontrivial normalized character moments to theory. For representation j, `E[χ_j(r)/(j+1)] = exp[-j(j+2)t/2]`. Check uniform axis and correct quaternion sign behavior. Verify `q` and `-q` remain distinct elements.
5. At u=1 use Haar as the prior. Bound `sup |K_t-1|` by `Σ_(j≥1)(j+1)^2 exp[-j(j+2)t/2]`. Sum factor TV bounds for full product dimensions. Apply the same 10^-3 bound as the torus.

Do not substitute a one-step exponential Gaussian for this kernel if implementation is difficult. If the SU(2) tests cannot pass within the D0 budget, mark this factor blocked, report the reason, and execute only the already validated Euclidean/toroidal D1 tranche. Do not claim a negative SU(2) performance result from an invalid implementation.

### 2.6 Reverse SDE and score matching

Let `p_u` be the marginal density with respect to Riemannian volume (or normalized Haar on compact factors; a constant normalization does not change its score). Let sθ(g,u,c) be the predicted gradient of log p_u, left-trivialized in the chosen orthonormal basis. No direct group-valued output is necessary.

For compact Brownian factors, in a positive backward step δ=u_j-u_(j-1), use the first-order exponential Euler step

    g_(u-δ) = g_u exp_G(a δ sθ(g_u,u,c) + sqrt(a δ) ξ).

For the Euclidean OU factors the corresponding reverse step is

    x_(u-δ) = x_u + δ[(λ/2)x_u + λ sθ(x_u,u,c)]
                    + sqrt(λ δ) ξ.

Use the score at the current pre-update full product state; update factors simultaneously. This is a reverse-time SDE discretization, not a finite-time posterior transition. Do not reverse the noise sign, omit the OU drift, use probability-flow ODE coefficients, or add the forward and backward drifts with the wrong sign. For a noncommutative product apply increments on the right consistently. Independence of forward increments across factors does not imply independence of the learned marginal: the network sees the complete state and predicts all components jointly.

Train with denoising score matching (DSM):

    L_DSM(θ) = E[(1/d_total) Σ_f w_f(u) ||sθ,f(gu,u,c)-c_f(gu,g0,u)||²],

where c_f is the exact conditional score of the forward transition on the corresponding factor. For R^r use `w_R=σ²(u)`; for compact factors use `w_f=a_f u`. Weights are strictly positive on the time grid. Equivalently predict `sqrt(w_f) s_f` with a scaled target, and divide by `sqrt(w_f)` before the reverse step. Implement this scaled-output form for numerical stability. The pointwise minimizer is the marginal score because the expected conditional score given gu (and c) is the marginal score. Weighting changes optimization emphasis, not that pointwise optimum. Include all factor and spatial components in the denominator. Do not use an arbitrary geodesic displacement, principal logarithm or sampled algebra noise as an exact DSM target.

Sampling: independent standard normals on Euclidean factors, independent Haar on compact factors; no data-dependent starting latent. Stop at ε and decode the result; this has small residual noise and is not exact time-zero sampling. Do not add a geometry-specific last denoising trick to only one arm. Report endpoint sensitivity if predeclared. Use fresh noise every step, explicit independent RNG for generation. No classifier-free guidance in the initial experiments. If later guidance is used, combine scores in the common Lie algebra, not group elements; charge extra NFE.

### 2.7 Numerical and optimizer policy

Score networks and encoder/decoder networks use ordinary real parameters and ordinary autodiff/Adam, no weight decay. Group-valued latents are activations and stochastic states; they are not directly optimized parameters. If an extension introduces trainable group-valued parameters, apply LGLRHv1 intrinsic update semantics, with a separate approved specification. The primary experiment intentionally holds ordinary network computation and optimization fixed, isolating the latent diffusion/representation pipeline as far as possible.

Train FP32, with AMP and TF32 disabled in reference and primary runs. Evaluate kernel targets and reference checks in FP64 (higher precision for a reference when necessary), cast validated targets to FP32 for training. Do not use global rounding/clamping as a substitute for geometry. Count kernel sampling/evaluation cost, any table preprocessing and transfers, quaternion operations, exp, wraps, trig and network computation.

## 3. D0 — correctness and synthetic-distribution gate

D0 is mandatory. Its purpose is to test the solver, kernel, scores and reproducibility before any image generation comparison.

### 3.1 Unit and statistical tests

- Group identities, inverses, associativity, quaternion exp and right-multiplication convention; finite differences of `f(g exp(η))`; circle feature and score invariance under integer shifts; SU(2) not quotient by sign.
- Euclidean and torus exact marginals vs repeated forward increments. SU(2) heat kernel positivity, normalization, endpoint limits, semigroup character moments, and convergence of a small-increment random walk to the heat law. Compare moments at u in {0.001,0.01,0.1,0.5,1}. Use 20k draws and independent RNG; for moments require absolute difference ≤ max(5 estimated standard errors, 0.005). Check radial empirical CDF against high-precision theory with KS distance ≤0.02; record actual results. These are numerical acceptance criteria, not formal hypothesis tests.
- Kernel integration error ≤ 10^-6 and radial CDF table vs independent quadrature ≤ 10^-4 in maximum absolute CDF error at test times. Conditional score vs finite differences in left-trivialized directions in FP64, scaled absolute error ≤ 10^-4 + 10^-3 |target| at representative well-resolved points. Cover endpoints analytically, tiny probabilities with high-precision references, wrap boundaries and large-time uniform limits; report excluded points and why. No silent invalid targets or discarded samples. Verify all time grid tables, not just five sample times.
- Test DSM target with Gaussian/OU analytic solution, torus heat law, SU(2) heat law and mixed product. Verify shapes, per-factor scale, deterministic replay and right multiplication. Verify reverse drift sign via analytic Gaussian example. Verify distribution-level correctness, not just a visually plausible path.
- Save and resume a short training/sampling run on CPU and approved accelerator; compare exact RNG sequences and numerical weights under documented backend settings. Validate checkpoint hashes and no test leakage.
- Terminal prior discrepancy bounds (§2). For compact product factors record full-product bound; for synthetic Euclidean data record conditional KL.

### 3.2 Synthetic learning protocol

Use dimension three to exercise all three primary geometry types (R³, T³, SU(2)). These tasks have explicitly given manifold-valued data; D0 is not spontaneous representation learning.

Train on independent samples from a balanced three-component mixture. Each compact component is a heat kernel of fixed initial time τ centered at a group point; under additional heat evolution its time is τ+a u. For R³ use isotropic normal components with covariance 0.04 I; under OU their means and covariances are analytic. Choose fixed centers before training:

- R³: (-1,0,0), (1,0,0), (0,1,0).
- T³: (0.12,0.22,0.32), (0.62,0.72,0.82), (0.90,0.10,0.55) in turns; τ=0.005.
- SU(2): exp(0,0,0), exp(1.4,0,0), exp(0,1.4,0); τ=0.08 in round Brownian time.

Analytic mixture scores are the component conditional scores averaged by posterior component responsibilities, using stable log densities. For compact synthetic data, generate the initial component samples from K_τ and precompute additional independently validated kernel/CDF tables at τ+a u for the oracle marginal (including refined sampler times); the ordinary DSM corruption still uses K_(a u). Validate oracle reverse sampling against **the target at ε**, not just the original time-zero target. For compact mixtures use Haar prior with the specified bound; for R³ use OU reference. For exact oracle comparison also allow sampling the true marginal at u=1 (diagnostic only, not an eligible generative baseline).

Use 3 seeds generated by a dedicated SeedSequence entropy 24121140, 10,000 score updates, batch 256, Adam lr 0.001, width 128, four residual MLP blocks, time embedding as in §4.3. Train with on-the-fly samples; fixed independent evaluation banks (20k points), never used for gradients. Report oracle vs learned sampler results at 128, 256, 512 NFE, score error to the analytic marginal score, scaled moments and unbiased MMD in invariant features with Gaussian RBF kernels (bandwidth median from reference training samples, multiplied by 0.5,1,2; average the kernels). Use disjoint real/reference sample banks to estimate finite-sampling variation. Preserve all nine runs if SU(2) valid; if one factor blocked, stop that factor before training and record it.

Gate for a valid D0 factor: all kernel/geometry/replay tests pass; oracle sampler at 256 or 512 NFE has moment errors ≤ max(5 SE, 0.02) for prespecified feature means and second moments, and MMD² ≤0.01 (report real-vs-real sampling floor); learned score must improve mean scaled marginal-score MSE over zero prediction by ≥25% and learned sampling MMD² ≤0.05 in at least 2 of 3 seeds at 256 NFE. Treat these as provisional engineering tolerances, not superiority thresholds. If a solver fails, distinguish numerical error from poor score learning. At most one pre-freeze documented implementation correction/retest and one 20k-update diagnostic for failed learned fit are allowed; no arbitrary search for a pass. A failed Euclidean or torus factor blocks D1; an isolated SU(2) failure blocks only that optional arm. Report a D0 completion note with exact evidence before freezing D1.

## 4. D1 — learned latent image diffusion (initial main experiment)

### 4.1 Datasets, splits and groups

Datasets: MNIST and Fashion-MNIST, canonical 28×28 grayscale, intensities [0,1]. Do not supply class labels to the unconditional encoder, decoder or score network. Use the official 60k training set split into 55k train / 5k validation by one frozen stratified permutation per dataset (split seed derived from master entropy 24121141); official 10k test untouched until cohort closure. No augmentation in D1. Record actual dataset source, version, download checksum and split indices. Dataset access is subject to local policy; do not silently replace an unavailable dataset.

Candidate groups at d=12:

| ID | Group | Intrinsic dimension | Feature width |
|---|---|---:|---:|
| E12 | R^12 | 12 | 12 |
| M04 | R^8 × T^4 | 12 | 16 |
| M08 | R^4 × T^8 | 12 | 20 |
| T12 | T^12 | 12 | 24 |
| Q12 | SU(2)^4 | 12 | 16 |

Q12 is eligible only if D0 SU(2) passes. Predeclare its status before any D1 training; do not remove it based on D1 validation rankings. No mixed torus/quaternion arm or broader dimensional sweep in the initial study. Use 8 fresh paired seeds from SeedSequence entropy 24121142, unique across earlier experiments; freeze the actual integers and independent initialization, minibatch, corruption and generation streams. Within dataset/seed, pair minibatch indices, time indices and generation evaluation IDs; use matched normals where compatible, but do not claim identical noise laws.

Total D1: 2 datasets × 5 geometries × 8 paired seeds = 80 end-to-end pipelines (64 without Q12), each with an independent autoencoder and score network. Do not share pretrained weights across geometries except common frozen evaluation networks. This is exploratory on fixed official splits; uncertainty across training seeds does not measure generalization across data distributions.

### 4.2 Learned group-valued autoencoder

Use a deterministic image autoencoder, not a VAE; the diffusion model learns the aggregate latent distribution. This deliberately avoids conflating diffusion geometry with a geometry-dependent variational prior. No adversarial losses or latent prior regularization in the primary D1 comparison.

Reference architecture (same skeleton across groups):
- Encoder: Conv2d 1→32 and 32→64, kernel 4, stride 2, padding 1, SiLU; flatten 64×7×7; Linear to 128 with SiLU, Linear to d=12. Final layer output is a real algebra vector, mapped to G by coordinate identity, quotient, or quaternion exponential factorwise. Initialize all real layers with a common deterministic initialization policy (fan-in scaled; zero biases); encoder final layer scaled 0.1 relative to ordinary initialization for all groups, not only compact groups.
- Decoder: invariant features of group-valued code, Linear to 128 with SiLU, Linear to 64×7×7 with SiLU, reshape; transposed convolution 64→32→1, kernel 4 stride 2 padding 1, SiLU intermediate, sigmoid output. Use no skip connection around the latent bottleneck. Decoder may not read the original image, encoder activations, unwrapped phase, or Lie algebra preimage of a quaternion.
- Objective: mean pixel MSE, averaged across batch and pixels. Record L1, PSNR and common-feature reconstruction discrepancy as secondary.
- 20,000 Adam updates, batch 128, lr 0.001, betas (.9,.999), eps 1e-8, no decay; no LR schedule in primary. Validation reconstruction MSE every 1,000 updates, checkpoint earliest minimum. Primary pipeline uses terminal autoencoder, frozen; also record best autoencoder checkpoint but do not train a second score model per checkpoint. This avoids architecture-dependent stopping. Terminal reconstruction quality is part of the comparison.
- Freeze encoder and decoder; cache training and validation codes with encoder checkpoint hash; compute Euclidean train-only normalization as §2.3 and store inverse. Cache compact coordinates in canonical representation but do not use canonicalization as a learned feature. Never optimize encoder/decoder jointly with the diffusion network in this study.

Report dimension, storage width, feature width, parameter counts separately for encoder and decoder. The same skeleton should yield a small parameter difference. If any candidate differs by >5% total trainable scalars relative to E12, choose the nearest integer decoder hidden width to match counts (tie lower width), with encoder unchanged. Freeze and publish widths before primary training; if no width in [64,256] meets 5%, stop and request protocol review. Report actual differences; no dead/dummy parameters to create artificial matching.

### 4.3 Score model and training

Use a Euclidean MLP for every geometry; do not import Heisenberg residuals or manifold-valued network weights. Input: all invariant latent features plus a common 64-dimensional Fourier time embedding `sin(2π f_i u),cos(2π f_i u)`, with 32 fixed frequencies log-spaced from 1 to 100. Concatenate, Linear to width 256; four residual blocks `h <- h+Linear(SiLU(Linear(h)))` with internal width equal to hidden width, final Linear to d scaled score components. Use standard fan-in init, zero biases, residual last weights scaled 0.1 and zero output bias for every arm. No normalization dependent on geometry, dropout, EMA or self-conditioning in primary. Determine candidate hidden widths nearest E12 parameter count (integer width in [128,384], tie lower width, tolerance 2%); freeze and record. Do not expand output size to ambient coordinates. Use the same time embedding and number of layers throughout.

30,000 Adam updates, lr 0.001, batch 256, betas (.9,.999), eps 1e-8, no weight decay. Sample images via cached codes in a deterministic shuffled epoch stream; sample time and geometry noise independently. Train exact DSM scaled targets. Record training and validation DSM by factor and time bin (use a fixed validation corruption bank). A separate generator seed is used for each evaluation; no training on generated images.

Fixed milestones: initial, 1k, 3k, 5k, 10k, 20k, 30k for score; AE initial, 1k, 3k, 5k, 10k, 20k. Additional validation-selection checkpoints as needed. Store complete optimizer states for both stages. Evaluate validation generated-image KID at 5k,10k,20k,30k with 1,024 generated images (128 NFE), matching number of validation images and fixed evaluation seeds per checkpoint. For this smaller validation estimate use four disjoint blocks of 256 real and 256 generated images with the same kernel and diagonal exclusion as the primary metric. Choose earliest minimum validation KID as secondary score endpoint. If scoring is infeasible within approved budget, stop and report; do not substitute test-based checkpoint selection. Primary endpoint is always terminal score + terminal AE.

### 4.4 Common-space evaluation, reconstruction and priors

Use a single frozen evaluation network per dataset, independent of all candidate geometries. Train a small classifier from scratch on training images/labels only, with fixed architecture (Conv 32/64, pooling, 128-dimensional penultimate features, linear 10-class head), Adam lr 0.001, batch 128, 10k updates; select earliest best validation accuracy. Require validation accuracy ≥97% on MNIST and ≥85% on Fashion-MNIST; otherwise correct evaluator before the main freeze with one documented predeclared extension to 20k steps. A failed evaluator blocks main evaluation. Freeze weights, normalization and feature statistics and hash them. Labels are for evaluation only, not generative model training. Report classifier accuracy and calibration; this evaluator is task-specific, not an official ImageNet FID model.

Primary discrepancy: **KID-style unbiased polynomial MMD²** in this common 128-dimensional feature space, using `k(a,b)=(1+a·b/128)^3`. Standardize features by frozen training-feature mean and SD (floor 10^-3), same for real and generated images; record feature magnitude and outliers. For n real and m generated points, exclude diagonal within-sample terms and include all cross-sample terms. Use 10 fixed disjoint blocks of 500 real/500 generated images, average block estimates for each sampling replicate; a negative unbiased estimate is legitimate, do not clip to zero. Report full estimator definition and real-vs-real noise floor. This is a dataset-specific KID-style score; do not label it as standard Inception KID.

At terminal and selected endpoints generate 5,000 images per run using 128 NFE; compare to a fixed prespecified 5,000-image test subset (selected once per dataset via frozen stratified seed). Same subset and generation seeds across arms wherever meaningful. Use two independent generation replicates per endpoint (10k generated images total), average primary KID per training seed; replicates are not independent training observations. All test images and labels remain untouched by tuning. Report raw individual replicate scores. Common reconstruction metrics evaluated on all test images with the same frozen AE. Additional outputs:
- Pixel MSE, PSNR, reconstruction KID-style discrepancy (real vs their reconstructions) and exemplar grids.
- Generated-feature FID-style Fréchet distance (state feature extractor and numerical covariance treatment; not official FID).
- Class distribution / entropy, generated-class coverage, per-class evaluator counts and confidence; compare to real class distribution. Generative precision/recall in frozen features using k-nearest neighbors (k=3, matched sample counts) and train/test nearest-neighbor distances for memorization diagnostics. No classifier score alone proves image realism.
- Same decoder fed true held-out codes, terminal prior decoded without diffusion, and learned generated codes. These distinguish reconstruction limitations, unconditional prior effects and diffusion learning. A poor reconstruction baseline makes generative comparisons difficult to interpret; report this as a limitation rather than discarding an unfavorable arm.
- Latent diagnostics: per-coordinate training/validation variance, phase histograms and circular moments, quaternion antipodal/sign distribution and Haar moments, pairwise intrinsic distances, train/validation code occupancy, local encoder/decoder Jacobian norms on fixed probes, score norm/target by time, sample endpoint norm and quaternion correction, and prior mismatch. A torus encoder may occupy a small chart or have uneven coverage; do not force uniformity or conclude winding from finite samples.

Sampling sensitivity on a frozen subset of the first two seeds per cell, using validation only: 64,128,256,512 NFE with the same endpoints and 1,024 generated images; use the same four-block validation KID estimator. For 64 use every fourth grid point. No choosing the best NFE per arm after test. Compare at equal NFE and report matched wall-clock points where observed support permits.

### 4.5 Controls for representation vs diffusion

Primary D1 compares complete geometry-specific AE+diffusion pipelines. Its effect includes the representational bottleneck, noise law, score features and sampler. It does not isolate any single causal factor.

Required inexpensive diagnostic controls: reconstruction-only, prior-only and oracle-code decode (§4.4), training and validation terminal-noise mismatch, equal NFE vs measured time, and parameter counts. In addition use the first two paired seeds per dataset for a **validation-only coordinate-noise control** on M04/M08/T12: take the *same frozen codes and decoder* and map torus factors to a fixed representative interval [-0.5,0.5), standardize all storage coordinates using training-only stats, fit an ordinary Euclidean OU score model with the same architecture budget and 30k updates, then undo normalization and wrap periodic components before decoding. This adds 12 score runs (2×2×3). The control is deliberately chart-cut dependent; it isolates the effect of an alternative coordinate noising/denoising pipeline with an unchanged decoder, not an intrinsic topology-free identification. Document the chosen cut, count cross-boundary discontinuities; no per-example cut adaptation. Do not call this a mathematically equivalent Euclidean manifold model. No analogous global-coordinate SU(2) control is mandated. A future same-code comparison on globally parametrized noncompact groups would be a separate experiment.

If the Euclidean encoder fails the specified reconstruction gate, conduct one validation-only capacity diagnostic on E12 and T12 (first seed per dataset): double AE convolution channel counts and hidden dense widths and use 40k AE updates, same latent dimension, followed by 30k score updates with the ordinary score model. Trigger only if E12 terminal validation PSNR <20 dB on MNIST or <17 dB on Fashion-MNIST. These are engineering thresholds, not a ranking criterion. If the baseline remains inadequate, mark the corresponding benchmark uninformative, do not launch a larger unapproved sweep.

## 5. D1 statistics and interpretation

Positive gain = KID(E12) - KID(candidate), measured in the fixed common feature normalization above. Primary family: four geometry contrasts per dataset, eight total if Q12 passes D0; if Q12 blocked, six total, freeze family before D1. Practical gain threshold δ_KID=0.005 (raw KID-style MMD² units). This is a proposed operational threshold, not a universal perceptual threshold. Before the freeze, report real-vs-real variability and pilot KID scale; if scale is unusable, ask the owner to approve a revised threshold before main training. Never revise based on held-out results.

Compute paired seed differences, mean, SD, median, per-seed values, pointwise 95% paired Student interval and Bonferroni simultaneous 95% intervals over the frozen family. Report paired bootstrap sensitivity resampling whole seeds (20,000 replicates, frozen seed). Label "practical gain supported" if simultaneous lower bound >δ_KID; "harm supported" if simultaneous upper bound <0; "practical gain excluded" if upper bound <δ_KID (distinguish from harm); otherwise inconclusive. This is a modest seed count and fixed split; wide intervals are expected. The sampling replicates reduce Monte Carlo noise, not increase degrees of freedom. Secondary validation-selected, quality, class, wall-clock and chart-control outcomes are exploratory unless independently preregistered. Never treat thousands of generated images as independent training replicates.

Report all cells, including incomplete or nonfinite runs, failed generation and invalid outputs. No silently dropping seeds or sampling failures. Require all planned runs to resolve before test access; report available-pair estimand and complete-pair sensitivity if failures occur. Keep a failure count and reason, do not equate hardware interruptions with model instability. No selective retries with new hyperparameters. If one pipeline wins only via superior reconstruction, call it an end-to-end pipeline result; if reconstruction is similar but KID differs, that is suggestive, not definitive, about diffusion dynamics. If a group beats the baseline at equal updates/NFE but not equal runtime, report both.

## 6. D2 — spatial latent, class-conditional generation (gated)

Do not launch until D1 report is reviewed and the owner approves the frozen D2 plan. D2 asks if a promising geometry or a scientifically useful negative control scales to spatial latents and class conditioning. CIFAR-10, RGB 32×32, [0,1]; 45k/5k stratified train/validation from official train, official test held out. Use fresh seed entropy 24121143 for split and 24121144 for six paired training seeds. No augmentation initially; label conditioning is equally available to all arms. Dataset has explicit semantic classes, not Lie group coordinates.

### Proposed fixed architecture and run grid

- Spatial autoencoder: two stride-2 convolution stages 3→64→128 with kernel 4 and padding 1, SiLU, followed by 1×1 projection to 12 algebra channels at each 8×8 site. Group exp/quotient independently at sites; decoder reads invariant features, 1×1 projection to 128, transposed convolutions 128→64→3 to recover 32×32, SiLU/sigmoid. Latent G^64, intrinsic dimension 768. No encoder skip to decoder. Reconstruction objective pixel MSE. Freeze terminal AE and train-only Euclidean channel statistics computed over all train images/sites.
- Score network: spatial U-Net reading invariant channels; initial 3×3 conv to base width 64; levels at 8×8,4×4,2×2, widths 64,128,128, two residual conv blocks per level (GroupNorm with group count dividing width, SiLU, 3×3 convs, additive projected condition), downsample stride 2, upsample nearest-neighbor + conv; skip connections within the U-Net only; 1×1 output to 12 scaled tangent channels. Time embedding §4.3 and learned 10-class embedding (128) combined by MLP and passed to blocks. Choose nearest base width multiple of 8 in [48,80] for 5% parameter match or request review. All factor operations are pointwise; score jointly processes all sites.
- Default candidate arms E12, M04, Q12 (only if Q12 validated), each applied at all sites. If D1 validation alone motivates M08 or T12 instead of M04, owner can nominate one periodic candidate before D2 freeze; never select by D1 test ranking and call D2 a confirmatory D1 replication. At least E12 and one periodic candidate. No more than three arms × six seeds =18 pipelines.
- Proposed budget: AE 50k updates batch128, score 100k updates batch128, Adam lr 0.0005 for both, no decay, FP32. Evaluate validation generations every 10k score updates, main sampling 128 NFE plus validation sensitivity 64/256. Preserve initialization, 5k/10k/20k/50k/100k as applicable, best and final. Fresh sampling and label streams; generate balanced labels, no classifier-free guidance.
- Priors: same OU and heat processes, but full product TV/KL bound must be checked with N=64. For compact factors increase rate only if bound fails, before freeze, minimal predeclared adjustment e.g. multiply rate by 1.25 until total bound ≤10^-3. For Euclidean check total average conditional KL ≤0.01 per full latent as well as per-coordinate bound; adjust λ before freeze if needed. Record rate changes and their consequences. Do not apply incompatible torus/SU(2) metric scales.

Evaluation: primary KID-style or standard Inception KID chosen and frozen before D2 (if pretrained evaluator weights are available and approved, report exact feature implementation and preprocessing; otherwise train common CIFAR classifier with validation-only selection, same principle as D1). Generate 10k terminal samples per run with balanced classes, compare to class-matched official test; classifier conditional accuracy, per-class quality/coverage, precision/recall, reconstruction fidelity, NFE and wall-clock. Predeclare practical threshold, paired inference and full contrast family in an owner-approved D2 config before training. Use 5k validation images and 1,024 generated for checkpoint selection; no test tuning. Six pairs give limited power; D2 is exploratory unless a powered independent protocol is approved.

Gate to D3: D2 machinery passes correctness and produces recognizable diverse conditional samples with a credible Euclidean baseline. Require at least one geometry to warrant further study on either performance, sample efficiency or mechanistic grounds documented in the D2 report; owner approval still required. If D2 is uniformly unpromising, closing Branch D is a valid outcome.

## 7. D3 — text-conditioned latent diffusion (gated research extension)

The text encoder conditions the denoiser; it does NOT replace the image encoder or initialize the image latent. During training, image x is encoded to g0, caption c is encoded separately, and score matching learns `sθ(g_u,u,τ(c))`. At generation initialize noise on G^N independently of text and apply the conditional reverse SDE, then decode.

Do not reproduce full-scale Stable Diffusion in this branch. Use a deliberately bounded pilot:
- Candidate public dataset: COCO 2017 captions with a deterministic 20,000-image subset of train2017 and a disjoint 2,000-image validation / 2,000-image held-out subset of val2017, at 64×64 RGB. Split by image ID, all captions for one image in one split; fixed seed and hashes. Verify source, licenses/terms, storage and approvals before downloading. If unavailable, stop and propose a documented alternative to owner; do not silently change dataset. Use deterministic resizing/crop policy and one seeded caption selection per training visit. No scraping or remote model calls.
- Frozen shared pretrained text encoder, proposed CLIP ViT-B/32 text tower (local weights, exact model revision and tokenizer hashed). Cache token-level contextual states and padding masks; no geometry-dependent text encoder or class label shortcut. Verify checkpoint license and access. If unavailable, request owner approval for a small shared train-only text encoder alternative.
- Spatial AE: adapt D2 to 64×64 with three stride-2 stages (64,128,128 channels), 8×8 product latent d=12 per site, same decoder principle. Freeze AE. Score U-Net as D2 with cross-attention at 4×4 and 2×2 levels; spatial queries attend to caption token keys/values, four heads, mask padding, residual real-valued attention. Same text features across arms. Score outputs d Lie algebra channels per site. No classifier-free guidance initially; if later enabled, both arms use matched guidance scale and charge two NFE.
- At most two arms, E12 and one owner-nominated non-Euclidean geometry chosen from D2 validation evidence; if no justified candidate, do not start. Four fresh paired seeds (entropy 24121145). Proposed AE 50k updates, score 100k updates, batch64, lr 0.0003, no decay. Primary sampling 128 NFE; validate prior bounds on product and freeze schedules. Limit outputs to research-quality 64×64 generation; do not claim comparability to pretrained industrial Stable Diffusion.
- Evaluation: common image-space KID/FID with a frozen image feature model; text-image alignment with a fixed independent evaluator when feasible (if using the same CLIP family as conditioning, disclose non-independence), diversity across repeated samples per prompt, caption-conditioned qualitative grids from a prespecified prompt list, reconstruction metrics, compute and NFE. Do not use text alignment as the only quality metric. Hold out 2,000 image-caption pairs with deterministic single-caption choice; generate at least 2 samples per prompt. Freeze statistical family, practical thresholds, evaluator and seed budget before launch. D3 is exploratory; four pairs cannot establish a broadly general result.

No downloading pretrained Stable Diffusion weights, replacing its latent encoder in place, or claiming compatibility without separate protocol. Changing latent geometry generally requires a compatible autoencoder and denoising network. D3 tests a small architecture inspired by latent diffusion, not a drop-in patch to an existing pretrained model.

## 8. Resource plan, gates, and stopping

Use one approved accelerator (CPU reference for D0). D0 budget ceiling 8 accelerator-hours plus bounded CPU reference/table preprocessing; D1 initial ceiling 72 accelerator-hours inclusive of pilots, AE, diffusion, chart/capacity diagnostics and evaluation. These are maximum proposed budgets, not reserved resources or runtime promises. Respect stricter administrator and owner limits. Conduct a short train/validation-only pilot on independent seed(s), 500 AE and 1,000 score steps for each eligible dataset/geometry, and benchmark 128-step generation on 256 samples. Include table setup, cached-code transfer, disk space, sample evaluation, concurrency and checkpoint storage in projection. Use a conservative measured projected total. If above ceiling, stop before main freeze and present reduced-grid/budget options; do not silently reduce primary seeds or change datasets. D2/D3 have no execution budget until approved separately; propose measured budgets based on stage pilots, no autonomous launch.

Count actual optimizer updates, examples, NFE, parameter scalars, intrinsic and ambient dimensions, measured train/eval/generation seconds, peak allocated/reserved memory, actual device type, GPU utilization, kernel table setup and sampling time, disk size, nominal FLOPs and transcendental/group operations. Compare equal steps and equal NFE first, plus curves on common wall-clock support; do not extrapolate. When using concurrent runs, shared-device group elapsed time is not independent serial runtime; record grouping and rotate order to avoid confounding. Do not use profiling estimates as measured latency. Use explicit synchronized timing and warmups for inference.

Close D1 at its frozen boundary. A supported meaningful gain merits an independent confirmation with fresh seeds and splits or a separately approved D2, not an unlimited grid search. Inconclusive intervals do not prove equivalence. If D1 and an approved D2 fail to show useful reproducible advantages on adequately fitted Euclidean baselines, consider closing this branch. Do not repeatedly change metrics, schedules or models to obtain favorable results. If a geometry is blocked by correctness, distinguish "unimplemented/invalid" from "performance failure." A single successful geometry does not prove the whole LGLRH program.

## 9. Reproducibility, implementation layout and artifacts

Suggested layout (adapt to existing package conventions without breaking earlier code):

    PHASE2_BRANCH_D.md
    configs/phase2/d/{d0.json,d1.json}
    toroidal/phase2/d/{groups.py,kernels.py,forward.py,reverse.py,score.py,
                       autoencoder.py,data.py,metrics.py,runner.py,analyze.py}
    tests/test_phase2_d.py
    scripts/run_phase2_d.sh
    notes/phase2/d/{IMPLEMENTATION.md,SCIENTIFIC-NOTE.md}
    results/phase2/d/{d0/,d1/}
    REPORT-PHASE2-D.md

Expose a reproducible CLI for tests, D0, pilot, freeze, train/resume, audit, evaluation, report and status. Stage D2/D3 configs may be documented templates; no execution without approval. Record Git revision, source hashes, exact dependencies, device/driver, deterministic settings, actual resolved config, seeds, dataset fingerprints, evaluator and cached code hashes, kernel grid metadata, all normalization stats, learning curves, sample metadata and command logs. Keep evaluation files separate from training inputs; enforce test lock until frozen cohort resolves and packet audit passes.

Every AE and score checkpoint packet includes full model and optimizer states, counters, sampler state/cursor, RNG states (CPU/GPU and dedicated streams), scheduler if introduced, geometry configuration and time grid hash, cache and AE identities for score checkpoints, metrics, best-selection metadata and format version. Save atomically; index and SHA-256 hash, verify resume on reference backend. Preserve initialization and all scheduled milestones, terminal and validation-selected snapshots. Store generator RNG seed and NFE/time grid with output sample banks. Preserve invalid samples and failure logs rather than silently regenerating until clean. Keep model weights, dataset copies, sample banks and large kernel tables outside Git in approved durable storage; commit compact summaries and exact reproduction/export instructions. Archive enough data to reconstruct any held-out generation and recompute KID independently.

Deliver per-run and paired-contrast CSVs, seed and panel manifests, completion and failure tables, D0 numerical tests and reference figures, AE reconstruction summaries, DSM curves, generation KID and fidelity/diversity metrics, time/NFE resource curves, geometry diagnostic summaries and fixed real/reconstructed/generated image grids. Include per-seed results and sampling replicate values. State which experiments were actually executed, blocked, deferred, or proposed; no fabricated runs.

## 10. Literature and mathematical provenance

This branch uses established score-based diffusion ideas; do not claim invention of geometric diffusion or of latent diffusion. Our empirical question concerns controlled learned-latent geometry comparisons on data with no prescribed group coordinates.

- De Bortoli, Mathieu, Hutchinson, Thornton, Teh and Doucet, *Riemannian Score-Based Generative Modelling*, NeurIPS 2022: https://arxiv.org/abs/2202.02763 . Reference for manifold DSM and reverse-time diffusion.
- Rombach, Blattmann, Lorenz, Esser and Ommer, *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022: https://arxiv.org/abs/2112.10752 . Reference for image autoencoding, frozen latent diffusion and cross-attention conditioning.
- Zhu, Chen, Kong, Theodorou and Tao, *Trivialized Momentum Facilitates Diffusion Generative Modeling on Lie Groups*, ICLR 2025: https://arxiv.org/abs/2405.16381 . Related but uses auxiliary momentum; not the overdamped algorithm mandated here.
- Bertolini, Le and Clevert, *Diffusion Generative Modeling on Lie Group Representations*, NeurIPS 2025: https://proceedings.neurips.cc/paper_files/paper/2025/hash/1a7d8921d5f097bcb474c9ee57e49ae3-Abstract-Conference.html . Related generalized score-matching approach; not identical to Brownian diffusion on a learned latent group.
- Fu et al., *Hyperbolic Geometric Latent Diffusion Model for Graph Generation*, ICML 2024: https://proceedings.mlr.press/v235/fu24c.html . Related non-Euclidean learned-latent setting.

For SU(2), the formula in §2.5 uses the round unit S³ spectrum `j(j+2)` and dimension `(j+1)^2`; a different Killing-form metric changes the eigenvalue scale. Verify every implementation constant from this stated convention and tests, not by copying a formula for a different group or metric. Derive the conditional-score identities and the image formula in the implementation note. The protocol is a proposed experimental design; its hyperparameters, stage budgets and practical thresholds are not claimed to be optimal. If the literature motivates a materially different algorithm, record it as a future extension rather than silently changing this study.

## 11. Immediate Codex task

1. Read `PHASE2.md` and this file; inspect existing code and environment. Create the independent Branch D package/config/tests and preserve all prior work.
2. Implement the group interface, exact OU/torus kernels, compact reverse sampler and DSM, then validated SU(2) heat kernel and sampler. Complete D0 tests and synthetic runs. Produce D0 report and gate decision.
3. For eligible factors, run the bounded D1 hardware pilot, freeze the actual manifest and execute D1 only if gates and resource ceiling are satisfied. Archive complete AE and score trajectories. Run test evaluation only after inventory audit.
4. Produce technical and scientific reports with positive, negative and inconclusive results; distinguish actual measurements from planned extensions and mechanistic hypotheses.
5. Stop at D1 completion (or earlier gate failure). Do not execute D2 or D3 without the owner's explicit approval. No automatic changes to A/B/C or other research programs.
