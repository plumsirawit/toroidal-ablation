# MTLRH — Phase I, Attempt 3
## Homotopy-expressive latent processing and probabilistic degree selection

**Implementation and experimental instructions for Codex**  
Project: `plumsirawit/toroidal-ablation`  
Status: exploratory protocol proposal; freeze the resolved protocol before the main runs.

## 1. Objective and motivation

Implement and execute a controlled third attempt of the Mixed Toroidal Latent Representation Hypothesis (MTLRH). Retain the categorical arithmetic tasks and original mixed latent architecture as far as possible, but remove the restriction that every toroidal residual block must have degree one.

Attempt 2 (see `PHASE1_ATTEMPT2.md`, `REPORT-ATTEMPT2.md` and `notes/attempt2/`) used quotient-compatible residual blocks with zero-decay Adam, and did not establish a practical improvement in the planned simultaneous-interval analysis. Mechanistic analysis of the modular-addition run at `d=k=1`, seed 253, suggests a specific architectural issue: the two learned embedding tables have high fourth-harmonic character coherence, while the processor belongs to the degree-one homotopy class. Direct extraction of the fourth harmonic improved decoding in a diagnostic but was insufficient for perfect arithmetic. The measured phase errors and decoder limitations remain possible additional bottlenecks. These observations motivate the experiment; they do **not** establish causality or guarantee that degree four is optimal.

We ask two complementary questions:

1. Can allowing other processor homotopy classes improve learning with a fixed intrinsic dimension and otherwise comparable architecture?
2. Can a trainable probability distribution over homotopy classes discover useful layer degrees without arithmetic-specific supervision?

The original MTLRH remains a comparison against the additive Euclidean baseline. Improvements over the degree-one toroidal control alone are useful architectural findings, not sufficient evidence for MTLRH. Report positive, negative and inconclusive results equally. Do not use test performance to steer architecture selection or training. Do not turn the project into an unrestricted search for a winning configuration.

## 2. Scope and unchanged conventions

Read the original research note and Attempt 2 specification and inspect the existing implementation before editing. Preserve Attempt 1 and Attempt 2 results, code compatibility and manifests. Use a separate Attempt 3 output namespace and do not overwrite or retrain prior completed runs.

For the primary experiment, restrict to intrinsic dimension `d=1` with the Euclidean control `k=0` and toroidal models `k=1`. Use both original tasks:

- Modular addition: `(a+b) mod 97`, 97 output classes.
- Ordinary addition: `a+b`, 193 output classes.

Inputs are categorical token IDs `a,b in {0,...,96}`. Preserve the two independent learned position-specific embedding tables, their additive combination, three ReLU residual blocks, the original invariant feature map and a linear decoder. Do not supply raw numerical input, Fourier character initialization, target group homomorphisms, target phases, arithmetic rules, auxiliary supervision or output-label ordering to the model. Use the original categorical cross-entropy loss.

Preserve the original Gaussian initialization and `1/(2*pi)` feature scale, the circumference-one quotient, and the original parameter-matching width rule for the deterministic network backbone. Use the original learning rate, batch size and optimizer conventions unless otherwise specified below. No weight decay, ES, VAE, trainable circumference, added harmonic features, general Lie groups or full integer-matrix search in the primary experiment. A higher-harmonic decoder is permitted only as a separately labeled mechanistic diagnostic.

## 3. Mathematical architecture

Write the intrinsic latent space as

$$X_{d,k}=\mathbb R^{d-k}\times(\mathbb R/\mathbb Z)^k.$$

For the main toroidal experiment `d=k=1`, store lifted scalar coordinates `z in R` (not a permanently chosen chart on the circle). The original feature map is

$$\phi(z)=\frac{1}{2\pi}(\cos(2\pi z),\sin(2\pi z)).$$

The two categorical embeddings produce `z_0 = E_a[a] + E_b[b]`. For each of the three residual blocks independently introduce an integer degree `m_l`:

$$\widetilde P_{m_\ell,\theta_\ell}(z)=m_\ell z+H_{\theta_\ell}(\phi(z)),\qquad
P_{m_\ell,\theta_\ell}([z])=[\widetilde P_{m_\ell,\theta_\ell}(z)].$$

Here `H` is exactly the original real-valued two-linear-layer ReLU residual branch, with the original biases and initialization. Compute the lifted update without rounding or clipping phases; use the invariant feature map whenever the state is read by a residual branch or decoder. The final logits are the original affine decoder on `phi(z_3)`.

For integer `n`,

$$\widetilde P_{m,\theta}(z+n)=\widetilde P_{m,\theta}(z)+mn.$$

The block therefore descends to the quotient and has degree `m`, and the composed processor has degree `m_1*m_2*m_3`. The original architecture is exactly `(1,1,1)`. A degree-zero layer is valid; it need not be constant. Negative degrees are valid. The product set for `m_l in [-M,M] cap Z` generally does **not** contain every integer between `-M^3` and `M^3`. Different triples with the same product can have different finite-width expressivity and training dynamics.

The Euclidean control is the unmodified `k=0` model: `z_{l+1} = z_l + H_l(z_l)`. Do not apply integer degrees to this control. The deterministic toroidal backbone uses the original width chosen to match the Euclidean width-128 parameter count for its task. Fixed degree constants do not count as trainable parameters. The stochastic arm adds 27 trainable real logits for `M=4`; keep the backbone width identical to the fixed-degree toroidal controls and report the extra parameters explicitly. Do not silently claim exact parameter equality.

### Why this removes a genuine restriction

A continuous circle-valued map of degree `m` admits a real lift of the form `m*z + h([z])`, where `h` is continuous and periodic. An expressive MLP on `phi(z)` can approximate `h`. Varying the integer degree expands the accessible homotopy classes; it does not imply that every map is represented by our finite-width network or that optimizing within a class is easy. In particular, the original processor has degree one and cannot globally realize `z -> [4*z]`, although it can approximate that behavior on finite samples. The integer-degree extension does not by itself ensure correct phase precision or decoding.

## 4. Fixed-degree controls (Arm I)

Use `M=4`. Train each listed configuration independently from scratch. Use the following 14 distinct toroidal triples, frozen before training:

| ID | Degree triple | Total degree | Purpose |
|---|---|---:|---|
| F01 | (-4,1,1) | -4 | Signed degree sweep |
| F02 | (-3,1,1) | -3 | Signed degree sweep |
| F03 | (-2,1,1) | -2 | Signed degree sweep |
| F04 | (-1,1,1) | -1 | Orientation reversal |
| F05 | (0,1,1) | 0 | Null-homotopic control |
| F06 | (1,1,1) | 1 | Exact Attempt 2 toroidal control |
| F07 | (2,1,1) | 2 | Second harmonic |
| F08 | (3,1,1) | 3 | Third harmonic |
| F09 | (4,1,1) | 4 | Fourth harmonic (post-hoc motivated) |
| F10 | (1,4,1) | 4 | Fourth harmonic in middle block |
| F11 | (1,1,4) | 4 | Fourth harmonic in final block |
| F12 | (2,2,1) | 4 | Distributed harmonic processing |
| F13 | (2,1,2) | 4 | Distributed harmonic processing |
| F14 | (1,2,2) | 4 | Distributed harmonic processing |

Add the unchanged Euclidean baseline `E00` at `d=1,k=0`. This is a targeted control grid, not the full enumeration of `9^3=729` degree triples. In particular, do not infer anything about untrained fixed triples from this grid alone.

Train the unchanged controls again under the Attempt 3 execution path. The Attempt 2 runs may additionally be used as a reproducibility comparison, but do not mix archived and newly generated runs in the primary analysis. Pair each configuration by seed and minibatch order. Where identical tensor shapes and seeds permit, the toroidal backbones should have identical initial weights across all fixed-degree and stochastic arms. Use a separate RNG for degree sampling.

## 5. Probabilistically learned degrees (Arm II)

### 5.1 Parameterization

For each layer `l=1,2,3`, introduce a separate categorical distribution on `{-4,-3,-2,-1,0,1,2,3,4}` with trainable logits `alpha_l in R^9`:

$$p_\ell(j)=\operatorname{softmax}(\alpha_\ell)_j,\qquad
p_\alpha(\mathbf m)=\prod_{\ell=1}^3 p_\ell(m_\ell).$$

The factorization specifies three independent choices conditional on the current logits. It does not claim that the best choices across layers are statistically independent. The joint MAP triple is the tuple of the three marginal modes, with deterministic tie-breaking (lowest integer for an exact tie). Use a single global sampled triple per minibatch, not per example, token or coordinate. Every actual forward pass uses a genuine integer triple.

Do **not** replace `m_l` with its expectation, a continuous weighted average, a soft Gumbel-Softmax value, or a rounded trainable real with an unvalidated gradient surrogate. Fractional degrees do not descend to the torus. Do not average lifted latent states across different degree choices. Averaging scalar losses or output probability distributions across valid deterministic models is permitted for diagnostics. The primary experiment uses no straight-through estimator, Gaussian mixture, or Bayesian posterior inference; a categorical distribution is a direct finite distribution and is sufficient for the proposed question.

### 5.2 Objective and gradient

For fixed batch `S`, let `L_S(theta,m)` be the ordinary mean cross-entropy from the integer-degree model. The architecture-search objective is

$$J_S(\theta,\alpha)=\mathbb E_{\mathbf m\sim p_\alpha}[L_S(\theta,\mathbf m)] - T_t\sum_{\ell=1}^3\mathcal H(p_\ell).$$

The entropy term applies only to the degree-selection logits, never to the task loss or continuous backbone. Report task cross-entropy separately from the search objective. When holding the other two degrees fixed and enumerating one layer `l`, define

$$L_j=L_S(\theta,(m_1,\ldots,j,\ldots,m_3)),\qquad
\bar L=\sum_j p_\ell(j)L_j.$$

Then the exact conditional expected-loss gradient is

$$\frac{\partial \bar L}{\partial\alpha_{\ell,j}}=p_\ell(j)(L_j-\bar L).$$

Averaging this conditional gradient over the independently sampled other degrees gives the corresponding expected-loss gradient, at fixed weights and probabilities. This is a conditional marginalization / Rao-Blackwellized score-function estimator, not differentiation through an integer. It is lower variance with respect to the enumerated coordinate, but shared-weight training can still favor prematurely specialized architectures.

### 5.3 Exact training procedure

Use ordinary Adam on backbone weights. Use one independent Adam optimizer for each layer's nine categorical logits (so that moment-step counters for unscheduled layers are not advanced). Both Adam variants use betas `(0.9,0.999)`, epsilon `1e-8`, zero weight decay. Backbone LR is `0.003`; degree-logit LR is `0.01`. Initialize all 27 logits to zero. The degree optimizer settings are proposed defaults, not empirical optima. Do not tune them based on the held-out test set.

At every successful backbone update, `t=1,...,30000`:

1. Draw the same deterministic training minibatch used by the paired fixed-degree runs. Capture the current probabilities and sample all three integer degrees independently with the dedicated degree RNG.
2. Evaluate that sampled architecture and compute the ordinary task gradient with respect to backbone parameters. Do not backpropagate through the categorical draw.
3. For updates `t <= 1000`, keep logits fixed (uniform exploration warm-up); skip the remaining degree-gradient computations. For `t > 1000`, select layer `l = 1 + ((t-1001) mod 3)` in round-robin order. **Before updating either optimizer**, evaluate the nine conditional alternatives on the same minibatch, the same current backbone weights and the same sampled other two degrees. Use `no_grad()` for these evaluations, and detach their nine scalar losses. Reuse the sampled loss if the implementation guarantees equivalent evaluation. Do not evaluate validation or test batches to train the logits.
4. Compute `J_l = sum_j softmax(alpha_l)[j] * detached_L_j - T_t * entropy(softmax(alpha_l))`. Backpropagate only into the selected logits and update only their Adam optimizer. The backbone gradient must remain the gradient of the original sampled task loss evaluated at the old weights, and the sampled triple must remain fixed for this update. The order of applying the two optimizers after computing both gradients is immaterial. Do not accidentally accumulate gradients from the nine counterfactual forwards into the backbone.
5. Perform exactly one backbone Adam update. Log degree samples, scheduled-layer counter, conditional losses or summaries, entropy, logits and probabilities at the prescribed logging points. Record actual forward/backward evaluation counts and optimizer step counts.

Temperature schedule (proposed exploration policy): no logit updates during the first 1,000 steps; for `1001 <= t <= 25000`, set `T_t = 0.1 * (25000-t)/(25000-1001)` nats, and use zero from step 25,000 onward. Evaluate entropy with stable log-softmax. Do not add extra probability floors, resampling based on performance, or ad hoc degree resets in the main run. Monitor whether entropy collapses prematurely and report this as a limitation. The temperature schedule regularizes the search distribution, not the circle-valued activation space.

Reference pseudocode (single-model, schematic):

```python
p = [softmax(a.detach(), dim=0) for a in alpha]
m = [sample_integer(p_l, degree_rng) for p_l in p]
weight_optim.zero_grad(set_to_none=True)
loss = cross_entropy(model(batch_x, degrees=m), batch_y)
loss.backward()  # only continuous backbone parameters
if t > 1000:
    l = (t - 1001) % 3
    with torch.no_grad():
        L = stack([cross_entropy(model(batch_x, degrees=replace(m, l, j)), batch_y)
                   for j in range(-4, 5)])
    logp = log_softmax(alpha[l], dim=0)
    q = logp.exp()
    objective = (q * L).sum() + temperature(t) * (q * logp).sum()
    degree_optim[l].zero_grad(set_to_none=True)
    objective.backward()  # only alpha[l]
    degree_optim[l].step()
weight_optim.step()
```

If CUDA graphs or batching are used, maintain actual integer-valued degrees throughout and keep captured buffers, optimizers and RNG streams independent per run. Never capture a Python constant degree accidentally when the degree should be resampled on each update. First implement and verify a simple eager reference. Compare accelerated implementations against the reference on identical sampled triples, batches and initial states. It is acceptable to use eager execution if the accelerated path is hard to validate. Degree selection must not introduce cross-model gradient mixing.

## 6. Deterministic evaluation (Arm III; no additional training runs)

At every validation logging step and checkpoint in the stochastic arm, choose the current joint MAP triple (marginal argmax per layer) and evaluate the deterministic network on the same full train and validation splits as the fixed controls. This is the primary deployment semantics. Track the sampled-training objective separately; do not confuse it with MAP training loss. Save the MAP triple together with the weights and logits at each checkpoint.

Primary endpoint: deterministic terminal test cross-entropy at exactly 30,000 backbone updates. Secondary endpoint: deterministic minimum-validation-loss checkpoint (including step zero, earliest tie-break), with its own saved logits and MAP triple. Report accuracies for both. Do not choose the final triple by test loss or by separately optimizing the layers after training. Do not silently report the best of 729 test-evaluated triples. The deterministic evaluation arm refers to evaluation of the stochastic runs, not independent retraining.

Optional secondary diagnostic: estimate expected validation task loss by averaging scalar losses across a fixed reproducibly sampled set of 64 joint triples at selected checkpoints, or enumerate all 729 triples if resources allow. Clearly distinguish expected loss from the loss of a probability mixture and from MAP loss. If performed, freeze the diagnostic sample stream independently of the training stream. This diagnostic is not used for model selection.

## 7. Main training protocol, grid and run accounting

| Setting | Main-study specification |
|---|---|
| Intrinsic dimension | 1 |
| Geometries | `k=0`, `k=1` |
| Tasks | modular and ordinary addition |
| Residual blocks | 3 |
| Baseline width | 128; original matching rule for toroidal backbone |
| Batch size | 256 |
| Backbone optimizer | Adam, zero weight decay |
| Backbone LR | 0.003 constant |
| Precision | FP32; no AMP or TF32 in reference run |
| Backbone updates | exactly 30,000 successful updates per run |
| Dataset split | original Attempt 2 split, seed 61297, same split hash |
| Paired seeds | 52, 79, 126, 253, 421, 608, 715, 992 |
| Evaluation cadence | step 0, every 200 updates, terminal |
| Saved milestones | 0, 1000, 3000, 5000, 10000, 20000, 30000, and validation-selected checkpoint |

Count the fixed-degree and Euclidean controls as 15 configurations, plus one stochastic degree configuration. With two tasks and eight paired seeds, the primary study contains `16*2*8 = 256` unique training runs: 224 fixed-degree toroidal, 16 Euclidean, 16 stochastic. Deterministic MAP evaluation adds no runs. Smoke tests, archive interventions and later replication are separately labeled and not included in 256. Do not duplicate the Attempt 2 initializers/LR diagnostics in this run.

Keep batch order fixed across each paired seed and all arms. Use independent RNGs for initialization, batch order, categorical draws and any diagnostics. Retain original data construction (group reversed operands together; ensure training class coverage); confirm original split digest and run count. Reusing the existing split and seeds is appropriate for debugging and direct comparison, but the degree grid and hypothesis were motivated by earlier results, including seed 253. Therefore the primary study is **exploratory**, not a fresh independent confirmation.

Control optimizer steps and sample exposure, not FLOPs. The stochastic arm does more forward evaluations than the fixed arms. Record wall time, actual counts, estimated training FLOPs (including conditional degree evaluations), peak memory and parameter counts. Where possible report performance versus compute as a secondary analysis, and explain that a step-matched advantage may not be a compute-matched advantage. Do not equate the extra forward work to zero cost. The original FLOP proxy may be retained for backbone updates, with a documented separate forward-only proxy for the conditional evaluations and the categorical computations. Account for any reused sampled loss.

No early termination based on validation rankings, no learning-rate tuning for individual configurations, no weight decay or gradient clipping in main study. If gradients diverge or are nonfinite, record failure rather than silently changing the algorithm. Measure derivative/Jacobian magnitudes: `dP_tilde/dz = m + dH(phi(z))/dz`, so multiple large degrees can amplify gradients substantially. A numerically unstable run is scientifically informative. Conduct validation-only smoke tests first, then freeze protocol, configurations, data hashes and code revision. Document any genuine implementation corrections before the freeze.

## 8. Mathematical and numerical correctness tests

Implement automated tests independent of model performance; do not skip them merely because the code trains.

1. **Quotient compatibility:** for every supported integer degree, check `P_tilde(z+n)-P_tilde(z)=m*n`, including negative and zero degrees. Check invariance of final logits, loss and gradients under integer shifts in each directly trainable periodic embedding entry and in initial latent inputs. Test composed blocks and different degree triples, and compare FP64 and FP32 with justified tolerances. Use small integer shifts to avoid artificial huge-phase roundoff.
2. **Homotopy degree:** verify the endpoint lift relation numerically and the product formula for all supported triples (or an exhaustive cheap algebraic test plus representative forward tests). Do not infer degree only from a coarse shortest-arc plot of a folded map; compare lifted endpoints and use adequate resolution for visualization.
3. **Regression:** `(1,1,1)` and `k=0` reproduce the original deterministic architecture with identical weights, outputs and gradient behavior. Verify matching initialization, data and parameter counts. Check exact known solutions with hand-set weights only in isolated unit tests, not in study initialization. Check fourth-harmonic extraction `(4,1,1)` with residual branches zero.
4. **Intrinsic Adam:** use equal optimizer states and integer-shifted lifted embedding copies; verify invariance over multiple updates. For the stochastic arm, condition both copies on identical sampled degrees and compare degree probabilities, conditional losses, degree gradients and Adam trajectories. Test the negative control that unconstrained fractional degrees break invariance; never use fractional degrees in study training.
5. **Categorical gradient:** compare the explicit conditional gradient formula, ordinary autograd of the finite weighted sum and finite differences (FP64), including the entropy term. For a small toy grid, verify conditional expectation over other degrees matches the full joint expectation gradient. Verify integer sampling support, per-batch global degree selection, independent layer RNG draws, finite gradients, no gradient leakage into theta from detached conditional losses, and no optimizer update on unscheduled logits. Verify `T_t`, warm-up and rotation counters exactly.
6. **Evaluation:** verify MAP tie-breaking, checkpoint selection, split isolation, exact batch cursor and successful update counts. For GPU/concurrent execution verify sampled triples and results against a reference eager path on fixed random streams. Test interrupted/resumed runs against uninterrupted runs for both fixed and stochastic arms, including probabilities and optimizer moments. Record tolerances and maximum observed discrepancies.

If any key correctness test fails, fix it before the frozen study. Do not claim bitwise equivalence across devices or software versions unless verified.

## 9. Checkpoint and reproducibility policy (mandatory)

The prior experiment initially omitted some Adam states. Do not repeat that omission. Preserve **all** scheduled model checkpoints, including initialization, plus the best-validation checkpoint. Each checkpoint must include or be durably linked to all of the following:

- Model state dict, including both token embeddings, residual and decoder parameters; explicit degree triple for fixed arms, all categorical logits for stochastic arms.
- Backbone Adam optimizer state (moments, step counters, optimizer settings), plus all three degree Adam states for stochastic arms. At step zero, the optimizer may legitimately have empty moment state; preserve its configuration.
- All relevant RNG states or exact independently reproducible random-stream identifiers/cursors (Python/NumPy/PyTorch CPU and CUDA if used, degree sampling, batch order), current successful update number, architecture schedule cursor, best-validation record and its checkpoint, configuration and source hash.
- Train/validation metrics, MAP degrees, categorical probabilities and entropies, and enough batch-stream information to verify continuation exactly.

Keep full training/validation curves and the degree-sampling trajectory (integer triple each update, or lossless compressed equivalent). Keep conditional loss summaries for each scheduled update, or store all nine losses if practical; at a minimum retain them at prescribed diagnostic intervals and document sampling frequency. Save checkpoint files atomically, deduplicate overlapping best/milestone/terminal files if convenient, but never remove a required checkpoint. Use durable storage accessible to the author, not an unannounced ephemeral location. Do not commit large binary checkpoints to GitHub by default.

Create machine-readable checkpoint index with run ID, task, geometry, fixed/stochastic degrees, checkpoint step, roles, model/optimizer/RNG paths, sizes, hashes, and resume availability. Verify all completed runs against the expected checkpoint schedule. Provide commands for copying/exporting the complete archive. On interruption resume exactly when possible; otherwise restart from seed with a new attempt ID and preserve failed/interrupted artifacts. Never report a warm-start with reset Adam state as an exact continuation. Test both resumption modes where applicable.

## 10. Mechanistic diagnostics

Use the full original Attempt 2 metrics: train and validation cross-entropy/accuracy, endpoint test metrics, gradient norms, optimizer updates, parameter counts, FLOPs, elapsed time, classification margins, decoder norms, and latent-coordinate distributions. In the stochastic arm, metrics are evaluated on the MAP model unless explicitly labeled as sampled or expected. Use identical measurement rules for all compared deterministic models.

For modular addition, analyze both operand embeddings at steps 0, 1000, 3000, 5000, 10000, 20000, 30000 and the best-validation checkpoint. Define

$$C_E(h,r)=\left|\frac{1}{97}\sum_{a=0}^{96} \exp\left(2\pi i(hE(a)-ra/97)\right)\right|.$$

Compute `h=1,...,16`, `r=0,...,96` for both toroidal operand tables. Save full spectra. The finite diagnostic range is not a claim that larger harmonics are irrelevant. Include nonzero-character peaks, common `(h,r)` coherence between both tables, fitted phase offsets, phase residuals relative to the ideal character and branch assignments for dominant harmonics. Compare with row-shuffled token nulls; for any inference account for maximization over harmonics and frequencies (and explicitly distinguish exploratory across-run comparisons). Retain real-coordinate Fourier power spectra for Euclidean controls. Never treat a high coherence value alone as proof of a learned algorithm. For instance, `C(4,-4)` near one can coexist with a poor direct character `C(1,-4)` and multiple branches.

For selected checkpoints (all seeds if tractable, at minimum prespecified seeds 52 and 253 across arms and the best/median/worst **validation** ranks separately):

- Inspect pre- and post-block phase distributions and circular concentration by target class, class centroid separation, angular errors and nearest-prototype classification. Fit prototypes or probe decoders using training data only. Compare phase error with `1/(2*97)` when an ideal faithful cyclic-character representation is appropriate. Report that the threshold pertains to nearest ideal phase decoding, not arbitrary decoders.
- Compute lifted derivatives/Jacobians on a dense phase grid (include orientation reversals, expansion and near-flat regions; distinguish layer and composed derivative). Use derivatives where defined, disclose grid resolution and ReLU nondifferentiability. Save plots of lifts and wrapped maps. Verify degree by the lift relation rather than coarse sampling.
- Record predicted class utilization (distinct argmax classes on the actual sampled domain and a dense latent grid), margins and classifier norm. Distinguish angular precision from floating-point precision. If checking FP64 evaluation of FP32 weights, do not call this FP64 training.
- Track inferred winding of ordered lookup-table samples and branch/phase-slip events if checkpoint density permits; label this as interpolation-dependent, not an actual invariant of the finite categorical input domain. The processor degree is a genuine invariant; the discrete encoder's inferred winding is not.
- For stochastic arms, plot each layer's degree probabilities and entropy, chosen MAP triple/product, empirical sampling frequencies and conditional loss profiles over time; compare timing of harmonic emergence with changes in degree preferences. Record degree-zero usage, high-product degrees and saturation/instability. A correspondence between a learned harmonic and a selected degree is a diagnostic observation, not sufficient proof of causation.

Use train/validation examples for mechanistic exploration during the study. Evaluate the test endpoints only after the intended sweep is finished and frozen. Any additional complete-domain or test-set diagnostics after completion are clearly labeled post-hoc and must not drive configuration selection. Do not use labels of test examples to fit any probe.

## 11. Focused archive intervention (separate exploratory diagnostic)

If the original seed-253 checkpoint is accessible, use its learned `d=k=1` modular embedding tables as a frozen input representation. Verify checkpoint identity and original baseline predictions first. Do not change the original checkpoint. Compare with matched diagnostic readout training on the original training split:

- Frozen learned embeddings, degree-one processor initialized as in the original architecture; retrain downstream processor and decoder.
- Frozen learned embeddings, exact fixed map `[z] -> [4*z]`, train a new original linear invariant-feature decoder.
- Frozen learned embeddings, trainable degree-four first block and degree-one remaining blocks; retrain processor and decoder.
- Frozen learned embeddings, original degree-one processor and a decoder with harmonic features `h=1,...,4` (include a direct fourth-harmonic readout); report its extra feature dimension and parameter count.

Optionally compare the original frozen processor with a fresh decoder to separate decoder failure from processor failure. Use a common, prespecified training schedule for fitted probes, e.g. Adam LR 0.003, 10,000 updates, original batch size and seeds 52, 253, 421; compare terminal and validation-selected endpoints. For exact-map and linear probe arms, an additional deterministic full-batch fit can be reported separately. Fit any ideal phase offset or class prototypes on training data alone. Report original trained model, diagnostic readouts and fixed-map results separately, including why they do not establish causation. If the original weights or source are unavailable, report that and skip this diagnostic rather than substituting an unrelated run. These are exploratory post-hoc interventions, excluded from main inference and run counts.

## 12. Evaluation, statistical analysis and fairness

Use held-out mean categorical cross-entropy in nats as the primary metric. Evaluate the test set only once the intended main training runs (including recorded failures) and validation selection are complete. The primary endpoint is terminal loss, secondary endpoint is best-validation loss, with accuracy and diagnostics separately reported. Retain per-seed values and all configurations.

Compare the stochastic MAP arm and every fixed toroidal triple against both relevant controls:

- MTLRH contrast: paired gain relative to Euclidean `E00`.
- Architectural contrast: paired gain relative to fixed degree-one `F06`.

Define positive gain as baseline loss minus candidate loss. Use the prespecified practical threshold 0.05 nats/example from Attempt 2. Per task the Euclidean family has 15 nonzero-geometry contrasts (14 fixed plus stochastic), and the degree-one family has 14 contrasts (13 other fixed plus stochastic). Across both tasks this gives 30 + 28 = 58 planned contrasts. For simplicity report a simultaneous two-sided 95% Bonferroni-adjusted paired Student interval across all 58 primary terminal contrasts (critical quantile `t_(7,1-0.05/(2*58))` for eight complete pairs), plus pointwise intervals and full raw differences. A lower bound above 0.05 supports a practical improvement under this interval procedure; an upper bound below 0.05 excludes a gain that large under the model assumptions; an interval entirely below zero supports harm. Report sensitivity via paired sign tests and Holm correction, noting their discrete power limitation and that they concern sign/median behavior rather than the mean. Do not shrink the planned multiplicity family after seeing results. Account explicitly for missing/failed pairs; do not fabricate losses or silently analyze only successful seeds as if failure did not occur.

Architecture placement comparisons among degree-four triples, trainable-degree versus selected fixed triple, best-validation outcomes, per-seed success fractions (50%, 90%, 99%), and diagnostic observations are secondary/descriptive. If adding formal contrasts, declare their separate multiplicity procedure before inspection. A fixed-degree winner selected from this grid can have an inflated observed gain. The factorized distribution may select triples absent from the fixed grid; report this without implying a fair independently trained counterpart exists. Comparing stochastic and fixed training at equal backbone steps tests a particular search protocol with extra compute and weight sharing, not a pure homotopy effect. Further controlled comparisons would be needed to isolate gradient scale, initialization, regularization and degree selection.

If promising, propose (do not automatically execute) a small independent confirmation on fresh, prespecified data splits and seeds. Select a limited contrast set using validation/development information only, freeze it, and report uncertainty across splits and seeds. Example proposed fresh split seed 61298 and new training seeds 13, 37, 73, 113, 179, 307, 541, 863; check for accidental reuse. No fresh test information is used to select those values. Attempt 3 uses the old split deliberately for direct comparison and must be labeled exploratory. Do not claim general superiority over transformers, arbitrary tasks or all Lie group architectures.

## 13. Outputs and repository structure

Keep original APIs and Attempt 1/2 execution paths reproducible. Prefer a small compatible extension of the shared backbone and a dedicated Attempt 3 runner (e.g. `toroidal/attempt3/`). Add configurations and scripts under `configs/attempt3/` and `scripts/`. Add dedicated correctness tests. Preserve output paths separately: `results/attempt3/`, `notes/attempt3/`, and a durable per-run checkpoint/log directory.

Required deliverables:

- `PHASE1_ATTEMPT3.md` and frozen resolved config, run plan, manifest, source revision, split and batch hashes, hardware/software versions, actual commands, and deviations if any.
- Tested model/optimizer implementation, reproducible runner and resume/export commands; correctness transcript and hardware pilot results.
- Machine-readable per-run and per-seed metrics, validation-selected and terminal endpoints, paired contrasts, aggregate summaries, categorical trajectories, spectra, phase/decoder/gradient diagnostics, run status/failures, and resource accounting.
- Complete indexed checkpoint archive as specified above. Document whether all 256 planned runs and all checkpoints have been verified; distinguish failures, skipped runs and interrupted attempts.
- `REPORT-ATTEMPT3.md` and human-oriented `notes/attempt3/SCIENTIFIC-NOTE.md` (or LaTeX note) documenting methods, all results, uncertainty, interpretation, and limitations. Include the frozen-encoder interventions separately if performed.

Required plots: per-task loss/accuracy by arm and degree triple; relative gains with confidence intervals; fixed-degree versus stochastic learning curves versus steps and cumulative compute; per-seed variability and terminal versus best-validation performance; probability/entropy and degree-product trajectories; harmonic coherence and phase-error evolution; processor derivative/wrapped map and class separation; resource/norm measurements. Plot fixed-degree controls in the specified order, not only favorable configurations. Do not imply that gaps in the set of attainable degrees are measured failures.

## 14. Future extension (not part of the primary 256 runs)

Do not begin a full higher-dimensional sweep automatically. If Attempt 3 is informative, propose a subsequent controlled extension with `d in {2,3,5,32}` and the original mixed space. A direct generalization uses an integer matrix per layer:

$$P_{A,\theta}(u,[v])=(u+H_{\theta,\mathbb R}(\Psi_k(u,v)),[Av+H_{\theta,\mathbb T}(\Psi_k(u,v))]),\qquad A\in M_k(\mathbb Z).$$

The induced map on the fundamental group is `A`; the composition acts by `A_3*A_2*A_1` in column-vector convention. Start with `A=m*I_k` if appropriate, then consider independent diagonal degrees. Full integer-matrix learning, hybrid stochastic search, simulated annealing, genuinely distribution-valued representations and general homotopy-class optimization belong to Phase II Branch C. Toroidal transformers (Branch A), general Lie group networks (Branch B), and higher-rank periodic tasks may build on Attempt 3 but are not to be implemented or benchmarked as part of this specification. A finite-dimensional family containing multiple homotopy classes does not guarantee easy search between them.

## 15. Execution sequence

1. Inspect the repository, preserve prior artifacts and map this protocol to the existing architecture. Verify the exact run grid, counts and expected resource usage. Check actual permitted hardware and storage; do not assume peak device throughput or long-lived local storage.
2. Implement deterministic degree support, reference stochastic trainer, independent optimizer state, checkpointing, and mathematical/numerical tests. Add accelerated execution only after equivalence checks.
3. Run validation-only smoke tests on the Euclidean baseline, identity toroidal control, representative signed/high-degree triples and stochastic arm. Confirm sampling, degree gradients, finite updates, artifact preservation and resource utilization. Freeze main protocol, code and data. Do not choose main defaults from test data.
4. Execute the 256 main runs, monitoring failures and preserving reproducibility. Finish all intended runs before opening test results; record any failures without changing settings to force positive results.
5. Evaluate terminal and validation-selected deterministic models, complete statistical and mechanistic analyses and optionally perform the separately labeled frozen-encoder interventions. Verify archive completeness and produce the reports and exact reproduction/export commands.
6. Recommend whether further independent confirmation or a higher-dimensional extension is warranted. Do not silently initiate Phase II, architecture optimization outside the specified grid, or a new long-horizon training campaign.

The objective is to establish what the architecture and optimizer can learn, not to make the hypothesis succeed. A result that rejects the tested implementation, exposes premature degree-distribution collapse, or demonstrates a mechanistic limitation is valuable.
