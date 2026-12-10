# Phase II — Branch A: Mixed toroidal latent transformers

**Priority 2 · Implementation protocol for Codex · Draft, 10 December 2026**

Read [PHASE2.md](PHASE2.md) first. This branch investigates MTLRH beyond the residual MLP and single cyclic arithmetic studied in Phase I. Execute it only when instructed; do not initiate B or C from this document. All defaults below may be revised by the owner before freeze, but do not adapt the main experiment after seeing held-out outcomes.

## A1. Scientific question

Can mixed Euclidean–toroidal token representations help a transformer discover and use multiple independent periodic structures without supplying a task-specific encoding? Test the number of periodic coordinates at fixed intrinsic token dimension. This is a new architecture/task setting; it does not erase the negative Phase I evidence. A single cyclic group has a faithful circle character, so adding more periodic dimensions need not help. For a product `(Z/pZ)^f` with p prime, a faithful group homomorphism into `T^k` requires `k ≥ f`: the p-torsion of `T^k` is `(Z/pZ)^k`. That statement does not give a lower bound for arbitrary nonlinear neural encodings. We test whether such structure is actually useful to a learned network.

## A2. Model family and quotient semantics

For `0≤k≤d`, each token's persistent residual-stream activation belongs to `X(d,k)=R^(d-k)×T^k`, with circumference-one flat periodic coordinates. Store real lifts `z=(u,v)` and use

```
phi(v_i) = (cos(2*pi*v_i), sin(2*pi*v_i))/(2*pi)
Psi_k(z) = concat(u, phi(v_1), ..., phi(v_k))  # d+k features
```

Every learned function reading a periodic coordinate must read its invariant features, not its arbitrary lift. Real lift arithmetic may only implement valid intrinsic additions. Keep token embeddings categorical and directly trainable; do not encode residue values, Fourier characters, true coordinate maps or modular addition into the input features. No learned integer homotopy matrices, probabilistic degree search, auxiliary geometric loss, noise, changed circumference or intrinsic distance attention in this initial experiment. Those changes could confound the question about the residual stream.

Use a small encoder-style transformer for sequence-to-vector classification. Append a single `[QUERY]` token. All input tokens are observed, so use full self-attention and read only the query's final representation. This is an attention-based sequence prediction benchmark, not an autoregressive LLM. A causal language model is a later extension. Use learned positional offsets added intrinsically to the token states (same table shape and initialization policy for all k). Use fixed maximum sequence length 8 operands plus query; no extrapolation to unseen position embeddings in the main experiment.

For each of two transformer blocks use the following precise skeleton. `LN_attn` and `LN_ff` act on invariant *Euclidean feature vectors*, never on periodic lifts. Use standard feature-space LayerNorm with epsilon `1e-5`, no learned scale/bias in the reference (identical policy for all geometries). For `k=0` this becomes a conventional pre-norm transformer with independent head/MLP width and an ordinary Euclidean residual stream.

```
r_i = LN_attn(Psi_k(z_i))
q_i^h = Q_h r_i; key_j^h = K_h r_j; value_j^h = V_h r_j
alpha_ij^h = softmax_j(q_i^h · key_j^h / sqrt(head_dim) + mask_ij)
att_i = W_O concat_h(sum_j alpha_ij^h * value_j^h)
z_i' = z_i +_X att_i                # R^d-valued lift of tangent increment
s_i = LN_ff(Psi_k(z_i'))
ff_i = W_2 GELU(W_1 s_i + b_1) + b_2
z_i_new = z_i' +_X ff_i
```

All projections are ordinary real-valued trainable maps with biases. Set `L=2` blocks, 4 heads, head dimension 8 (total projected attention width `a=32`) for both d values. Mask padding if ever used, and forbid padded tokens from contributing to query predictions. Main tasks are fixed length and need no padding. Final invariant features of query feed separate affine class heads, one for each output coordinate. No final normalization in the reference, no dropout, weight decay, tied input/output embeddings, or additional positional features. Use ordinary PyTorch softmax and GELU. No auxiliary state that can retain a representative of a toroidal lift. Group-valued activations are recomputed by autodiff; there is no optimization of intermediate tokens themselves.

The residual map on the joint token manifold is homotopic to identity, as in Phase I. Explicitly disclose this limitation. The task is discrete with Euclidean logits; a universal homotopy class guarantee is neither asserted nor required for this experiment. Do not silently remove the restriction, but assess if the failure resembles Phase I.

## A3. Parameter and initialization controls

Use a parameter-matched primary family. At k=0 set FF width `w0=128`. The learned feature projections and output heads gain `k` input features; attention width, block count and head count remain fixed. Compute actual trainable scalar counts from the model and match them by deterministically choosing the nearest positive integer FF width within `1..128` (minimize absolute mismatch; tie to smaller width). No validation-based width choice. If mismatch exceeds 1%, report and preserve it rather than changing unrelated widths. Supply a table of counts; do not assume that increasing k is free. For each task/d, a secondary structure-matched diagnostic uses w=128 for all k as defined in A7.

Initialize token embeddings and positional offsets with iid Gaussian std `1/(2*pi*sqrt(2))`; at k=0 and k>0 use the same common-coordinate initial draws by a dedicated seed stream. The query token is an additional categorical embedding. Use a documented standard fan-in rule for each real affine projection (e.g. Xavier uniform, zero biases), with output projection and FF second-layer weights multiplied by `0.25/sqrt(L)` for small residual increments. Use the same rule for every group. With feature LayerNorm this is a new initialization protocol; do not imply that it reproduces Phase I MLPs. Preserve the chosen exact implementation in the manifest. Keep metric/feature scaling fixed throughout the primary grid. The structural and parameter comparisons do not isolate every effect of feature boundedness, normalization or width; report them together with resource data.

## A4. Data: multivariate periodic sequence accumulation

Use p=5 and rank f. A single input token represents one full vector in `{-2,-1,0,1,2}^f` (equivalently a centered residue representative in `(Z/5Z)^f`). Assign all `5^f` vectors to categorical token IDs through a seeded random bijection. For each task, the input is a sequence of four operand tokens followed by query. The target is a vector of f class labels; no raw vector coordinates enter the model. Both periodic and nonperiodic tasks get identical input domains and sequence lengths at the same rank. Distinct output coordinates may have different numbers of classes. Use a mean of the f per-coordinate categorical cross-entropies. Report each component's accuracy and exact joint accuracy. Uniform guessing on periodic task has joint probability `5^-f`; the ordinary class distribution is not uniform, so also report train-label frequency baseline.

Main tasks:

| ID | f | Target |
|---|---:|---|
| A-mod-1 | 1 | Componentwise sum modulo 5 (centered representatives) |
| A-mod-2 | 2 | Same, two independent periodic components |
| A-mod-3 | 3 | Same, three independent periodic components |
| A-add-3 | 3 | Ordinary componentwise integer sum, each label -8 through 8 |

Generation must prevent the same unordered multiset of operands from crossing splits, because all four tasks are symmetric in the operand order. Represent each group by its sorted length-four tuple and sample or enumerate distinct groups uniformly, then take a fixed deterministic random ordering (avoid using target labels for selection except training coverage checks). For f=1 enumerate the `C(5+4-1,4)=70` multisets. Split 46 train / 12 validation / 12 test; materialize all distinct permutations of each multiset (report actual ordered sizes, rather than pretending all have equal multiplicity). For f=2 and f=3 use 10,000 train, 2,000 validation, 2,000 test distinct multisets from the available set of size `C(5^f+3,4)`; sample uniformly from multisets without replacement using an exact rank/unrank or deterministic rejection sampler. For each group retain up to 4 distinct uniformly sampled permutations (all if fewer), with group-specific RNG and no duplicates. The target is invariant to the chosen permutation. Pair the f=3 input examples across A-mod-3 and A-add-3. Split seed `240612`, vocabulary seed `241211`; record any coverage issue and class frequencies, including rare targets absent from a split. Ensure all component classes of training targets are represented; if needed, predeclare deterministic regeneration of the split before fitting using a specified increment of seed until training coverage holds, preserving the common f=3 split. Do not change a split after examining model performance. Report that this defines a grouped synthetic data distribution, not the iid ordered-input distribution if sampling is uniform in multiset rather than ordered pairs.

f=1 has extremely small training support and may be intentionally difficult; do not overinterpret. Verify that the f=3 ordinary and modular tasks use the same input groups and permutations. The choice p=5 reduces the dense class margin difficulty of p=97 and increases the number of independent periodic directions. It does not establish that a torus is necessary for the task.

## A5. Sanity checks and pilots

Before any main training:

- Prove and test quotient compatibility: translate arbitrary periodic input token lifts independently by integers. Check the resulting residual lifts translate by the same integers and the logits/loss and relevant parameter gradients agree, including through attention and normalization. For group-valued learned embeddings test full zero-decay Adam trajectory invariance in FP64 and representative FP32 tolerances; also test k=0 against the standard additive implementation. Do not test only the final feature map.
- Check shape invariants, padding/mask behavior, query-only readout, no test leakage, correct grouped split, independent seeds, class ranges, uniform/empirical frequency baselines and deterministic training/resume. Use a known oracle for labels. As a representation sanity check, demonstrate that a separate hand-set sum encoder can represent rank-f modular arithmetic using f toroidal coordinates and compatible cosine heads; it need not be an exact hand-set construction of the entire attention architecture. The oracle is not used for training or ranking.
- Include train-only small-subset memorization tests for both Euclidean and toroidal endpoints; report outcomes without modifying the main protocol based on the toroidal advantage. Smoke-test representative d/k/task combinations and measure resource usage. Check numerical drift, activation norms, LayerNorm gradients, trigonometric evaluation accuracy and finite gradients.

## A6. Primary grid

| Setting | Value |
|---|---|
| Intrinsic dimension d | 16, 32 |
| d=16 periodic coordinates k | 0, 1, 2, 3, 4, 8, 16 |
| d=32 periodic coordinates k | 0, 1, 2, 3, 4, 16, 32 |
| Architecture | Two attention + FF blocks, as in A2 |
| Tasks | A-mod-1/2/3 and A-add-3 |
| Seeds | 8 fresh seeds: 2027, 2053, 2081, 2111, 2141, 2179, 2203, 2237 |
| Optimizer | Adam, zero weight decay, betas (.9,.999), eps 1e-8 |
| LR and batch | Constant 0.003, batch size 128 |
| Updates | 30,000 |
| Evaluation | At step 0, every 200 updates, terminal (full validation; training full at milestones or a fixed train probe at other log points) |
| Checkpoints | 0, 1k, 3k, 5k, 10k, 20k, 30k and earliest best validation |
| Precision | FP32 reference; AMP/TF32 disabled, FP64 mathematical tests |

Total main grid: `14×4×8=448` independent training runs. First execute a predeclared validation-only tranche covering d=16, k in {0,2}, all four tasks, all eight seeds (64 main trajectories, not extra runs); complete the remainder only when the owner has approved the branch and there are no correctness or resource blockers. No test metrics during this tranche. Keep all arms in the planned grid when computing primary intervals if the study completes; otherwise state what was not run. Train every arm for exactly 30,000 successful updates. For f=1 where the training ordered set may be smaller than 128, use deterministic cycling shuffled examples to form full batches; use the same policy for all task ranks and report sample exposure, including repeats. Do not change batch size for small datasets. Compare equal steps within a task, not equal compute. If GPU resources cannot support the planned grid, stop with explicit status instead of silently reducing seed count or selecting favorable arms.

## A7. Bounded capacity and fairness diagnostics

After the main study, use validation metrics only to decide whether these prespecified diagnostics are needed (or the owner may authorize them in advance).

- Structure-matched comparison: d=16, k=0 and k=f, A-mod-2 and A-mod-3, first four seeds, FF width exactly 128 for all, 30k updates. This creates eight new trajectories for k>0; reuse the eight matching k=0 main trajectories. Report the parameter differences and compare separately. Do not tune widths based on test metrics.
- Undertraining/capacity: if either Euclidean rank-2 or rank-3 baseline has mean joint validation accuracy <50%, or both Euclidean and k=f variants have mean training joint accuracy <80%, run L=4 and baseline FF width 256 (parameter-matched) at d=16, k=0 and k=f on the affected periodic task(s), first four seeds, 30k updates and matched continuation to 100k. Continue corresponding original models to 100k when exact resume is possible. At most 16 new trajectories across two tasks. Use validation only until frozen diagnostic evaluation. This is a bounded check, not a new search for a winning geometry.
- Potential later tasks (not authorized here): order-dependent periodic recurrences, rotation sequence prediction, factorized tokenization, variable-length accumulation with explicitly defined positional extrapolation, and a small causal language model on a fixed publicly available corpus. Each requires its own data, metric and architecture protocol. Do not silently substitute a language model or provide task-specific input geometry. Direct distance-based attention, degree-expressive processing, and additional decoder harmonics are also separate extensions, not part of this reference architecture.

## A8. Endpoints and mechanistic work

Primary endpoint: mean per-coordinate terminal test cross-entropy. Secondary: component accuracy, exact joint accuracy, earliest minimum-validation checkpoint test metrics, learning curves, calibration/margins, parameter count and compute/runtime. Baseline-relative gain is measured against k=0 at the same d/task. The 48 primary comparisons are the 12 nonzero k settings across two d values times four tasks. Use simultaneous Bonferroni two-sided 95% paired t intervals across the 48 with practical threshold 0.05 nats per component, and pointwise intervals for exploration. Use the central charter for uncertainty and replication. Report per-task accuracy baselines; low absolute fit cannot establish a useful geometry advantage. A favorable mean at k=f is not evidence of an asymptotic rank law.

For rank f, calculate generalized character coherence in each periodic embedding coordinate for harmonics h=1..16 and all nonzero characters r in `(Z/5Z)^f`:

`C(h,r)=| mean_a exp(2πi(h*v(a) - <r,a>/5)) |`.

Use the vocabulary inverse only in the analysis, never in the model. Calculate real-coordinate Fourier power analogues. Report the span/rank over F5 of fitted character frequency vectors, coherence with calibrated shuffled-token nulls (max correction across frequencies/harmonics/coordinates, 256 reproducible permutations), within-class phase dispersion and class separation. Probe query state across blocks; measure attention patterns and order/permutation consistency; record feature norm, Euclidean coordinate RMS, decoder weight norms, gradient/activation magnitudes and Jacobian statistics on deterministic probes. Use matched probes for k=0. Do not identify high coherence alone with algorithmic correctness. If using oracle decoders or post-hoc intervention, fit/select using train/validation and report information provided and parameter differences.

## A9. Deliverables and stopping

Create implementation, unit tests, branch config, plan/manifest, reference and optimized execution modes if applicable, run logs, per-run CSV, paired contrast table, complete checkpoint index and hashes, figures and `REPORT-PHASE2-A.md` plus concise scientific note. Record train/val/test group counts and ordering, vocabulary mapping, split and code hashes, actual parameter counts and exact training commands. Archive model weights, optimizer states and replay information as required in PHASE2.md. Plot loss and accuracy vs k and k/d, rank vs observed optimum, learning curves vs updates/compute, per-seed differences, Fourier diagnostics, parameter counts, runtime and validation selection. Include every arm, even failures.

Stop after the prescribed grid and any bounded diagnostics. If no reliable gain appears on adequately solved baselines, close this initial transformer investigation without chasing more tasks automatically. If there is a promising gain, propose a fresh replication with new seeds/splits and comparable capacity. Do not infer LGLRH generally from this one branch.
