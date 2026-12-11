# Phase II, Branch B — Attempt 2

## Factorial investigation of noncommutative latent computation and intrinsic optimization

**Project:** Lie Group Latent Representation Hypothesis (LGLRHv1)  
**Status:** Proposed implementation protocol; freeze before study training  
**Scope:** Contractible latent groups, five-dimensional residual MLPs  
**Repository:** `plumsirawit/toroidal-ablation`, starting from branch `phase2b`

Read `PHASE2.md`, `PHASE2_BRANCH_B.md`, `REPORT-PHASE2-B.md`, and `notes/phase2/b/IMPLEMENTATION.md` before implementing this experiment. Preserve Phase I and the original Phase II Branch B experiment, including their scripts, configs, data, reports, and checkpoint formats. This file governs the new follow-up only; the existing branch specification remains the historical record. Do not launch Branch A, Branch C, or further Lie-group experiments under this instruction.

## 1. Motivation and research questions

The first Branch B experiment compared additive Euclidean residual networks with contractible Heisenberg-group residual networks. All 120 main runs completed. At intrinsic dimension five, the three models performed almost perfectly on componentwise addition, but the noncommutative task B-nc produced the following observed means:

| Model | Terminal test cross-entropy (nats/component) | Terminal joint accuracy | Validation-selected joint test accuracy |
|---|---:|---:|---:|
| R5 | 0.1318 | 85.93% | 88.46% |
| H3xR2 | 0.0728 | 93.22% | 96.39% |
| H5 | 0.0915 | 91.07% | 92.96% |

The H3xR2 mean paired loss gain was 0.0589 nats/component, with simultaneous 95% confidence interval [-0.0935, 0.2114]. No primary contrast cleared the prespecified practical threshold of 0.05 nats/component. The accuracy advantage was concentrated in a few seeds; it is not an independently confirmed effect. The study's bracket-removal intervention showed that trained nonabelian models use bracket terms, but did not determine whether these terms or the optimizer caused better learning. The original experiment also used a single vocabulary permutation and data split.

Attempt 2 asks:

1. Can the observed H3xR2 advantage on B-nc be replicated across fresh independent vocabulary permutations, data partitions and initialization/minibatch seeds?
2. How much of any gain is associated with the noncommutative forward operation, the intrinsic embedding optimizer, or their interaction?
3. Does any benefit transfer to a symmetric bilinear task not given by the Heisenberg group law? Does it persist on the ordinary additive control?
4. Is any advantage present in sample/update efficiency and measured wall-clock efficiency, as well as terminal performance?

This is a bounded follow-up, not an architecture optimization contest. A negative or inconclusive result is acceptable. Do not modify the backbone, task, optimizer, stopping rule, or statistical threshold to manufacture a favorable outcome. The intended scientific comparison is within a specific, explicitly defined family; it is not a proof or disproof of LGLRH across all Lie groups or learning problems.

## 2. Mathematical model and four-arm factorial

Fix the intrinsic dimension `d=5`. All latent states are stored in first-kind exponential coordinates `(x,y,z,u,v)` in `R^5`. The two laws used in the experiment are

$$
 g+ h=(x+a,y+b,z+c,u+s,v+t),
$$

and, for `g=(x,y,z,u,v)` and `h=(a,b,c,s,t)`,

$$
 g\star h=(x+a,y+b,z+c+\tfrac12(xb-ya),u+s,v+t).
$$

The second law is that of `H3(R) x R^2`; its inverse is negation and the Lie exponential/logarithm are coordinate identities. Both underlying manifolds are contractible. Use the same coordinate order in every arm, including the additive controls.

Define two binary factors:

- `F`: forward law. `F=0` uses addition for both operand fusion and all three residual blocks. `F=1` uses the Heisenberg product for both.
- `O`: embedding optimizer. `O=0` applies ordinary coordinate Adam directly to the embedding tables. `O=1` applies left-trivialized Heisenberg Adam to the two persistent embedding tables.

| Arm | F | O | Forward law | Embedding optimizer | Interpretation |
|---|---:|---:|---|---|---|
| B00 | 0 | 0 | Additive | Coordinate Adam | Euclidean reference |
| B10 | 1 | 0 | Heisenberg | Coordinate Adam | Algebra-only diagnostic |
| B01 | 0 | 1 | Additive | Intrinsic Heisenberg Adam | Optimizer-only diagnostic |
| B11 | 1 | 1 | Heisenberg | Intrinsic Heisenberg Adam | Full LGLRH configuration |

B00 and B11 reproduce the original R5 and H3xR2 designs, respectively, when supplied the original data, seed and hyperparameters. B10 and B01 are deliberately hybrid diagnostic controls, not additional claims about intrinsic LGLRH. In particular, B01 uses the Heisenberg law for parameter updates even though its forward computation uses addition. The forward factor must never accidentally determine the optimizer factor. Do not add H5, d=3, extra group families, or additional dimensions in this attempt.

### 2.1 Backbone

Preserve the original Branch B model:

- Two separate learned categorical embedding tables of shape `125 x 5`, one per operand role. Do not share these tables or supply numerical operand coordinates to the network.
- Fusion `g0 = E_left(a) op_F E_right(b)`, where `op_F` is the forward law. The separate tables ensure that the additive baseline can learn order-sensitive functions.
- Three residual MLPs `H_l: R^5 -> R^128 -> R^5`, ReLU, with biases. The update is `g_{l+1}=g_l op_F H_l(g_l)`. The Lie exponential is the identity in the chosen coordinates, so this is exactly the prior multiplicative residual construction in the nonabelian case.
- Three independent linear categorical heads acting on the final five-dimensional coordinate state. No harmonic expansion, extra polynomial features, layer normalization, skip paths, task-specific initialization, or auxiliary losses.
- Loss is the arithmetic mean of the three categorical cross-entropies (nats per output component). Joint accuracy requires all three component argmax predictions to be correct.

Use the original initialization rules and independent RNG streams in `toroidal/phase2/b/model.py`: embeddings Gaussian with standard deviation `1/(2*pi*sqrt(2))`, residual first-layer weights with standard deviation `sqrt(2/d)`, second-layer weights with standard deviation `0.25/sqrt(L*w)`, head weights with standard deviation `1/sqrt(d)`, and zero biases. Within each task and paired panel all four arms must start with bit-identical model tensors. Use identical minibatch sequences. Keep every network tensor, width and depth identical across the factorial arms. Parameter counts must match exactly within each task. Expect 5,651 trainable scalar backbone parameters for B-add and 5,747 for tasks with `(9,9,25)` heads. Optimizer state and temporary tangent increment tensors are not extra independent model parameters; report their storage separately.

### 2.2 Intrinsic optimizer

For a directly trainable embedding `g=(x,y,z,u,v)` and its ordinary coordinate gradient `p=(p_x,p_y,p_z,p_u,p_v)`, the orthonormal left-trivialized gradient is

$$
 \xi_g=(p_x-\tfrac12 y p_z,\ p_y+\tfrac12 x p_z,\ p_z,\ p_u,\ p_v).
$$

This is the pullback of the loss differential under `a -> g star exp(a)` at zero. It is **not** the ambient coordinate gradient except in the additive case or special configurations. Apply ordinary Adam moment recurrences to these basis coordinates. With bias-corrected moments, form

$$
 \delta_t=-\eta\,\widehat m_t/(\sqrt{\widehat s_t}+\varepsilon),\qquad
 g_{t+1}=g_t\star\delta_t.
$$

All coordinatewise operations above act in the fixed left-translated Lie-algebra basis. Use the left-trivialized Adam convention of the original Branch B; this is a basis-dependent adaptive method, not a claim about canonical Riemannian Adam or parallel transport.

The O=1 update must use the Heisenberg law even in B01. The O=0 update must be ordinary coordinate Adam even in B10. For all four arms, ordinary real-valued residual and decoder weights use identical ordinary Adam. Do not apply both Adam and intrinsic updates to the same embedding parameters. Preserve dense moment semantics for all embedding rows, including rows not present in the current minibatch. Backpropagate through the actual forward law, independent of the optimizer choice.

Reuse the existing temporary-increment implementation if possible: zero the increments before each Adam step, assign their gradients using the analytic pullback, step Adam with retained moments, and compose the resulting increments on the right of the persistent tables. Only these increments, not the persistent embedding tables, enter the O=1 Adam parameter group. Save the persistent tables and all optimizer moments and step counters for exact continuation. Coordinate Adam is a meaningful control because these exponential coordinates are globally valid; it is not an invalid ambient update that leaves the underlying manifold.

## 3. Learning problems

Use the same vocabulary as Attempt 1: 125 latent ground-truth triples `(x,y,z)` with each component in `{-2,-1,0,1,2}`. Assign vocabulary IDs by a fresh random permutation for each independent panel. Models see only these IDs. Each input consists of an ordered pair of IDs. The three output labels encode the following functions of the corresponding true triples `a=(x_a,y_a,z_a)`, `b=(x_b,y_b,z_b)`:

| Task | Output x | Output y | Output z | Head sizes | Label offsets |
|---|---|---|---|---|---|
| B-add | x_a+x_b | y_a+y_b | z_a+z_b | (9,9,9) | (4,4,4) |
| B-nc | x_a+x_b | y_a+y_b | z_a+z_b+x_a y_b-y_a x_b | (9,9,25) | (4,4,12) |
| B-sym | x_a+x_b | y_a+y_b | z_a+z_b+x_a x_b+y_a y_b | (9,9,25) | (4,4,12) |

B-add and B-nc retain the original definitions. B-sym is a new transfer benchmark: it has comparable output ranges and exact bilinear interactions, but the bilinear form is symmetric rather than alternating. It is commutative, and in fact its law is isomorphic to the additive group under the nonlinear coordinate change `z -> z - (x^2+y^2)/2`. Do not characterize it as a novel nonabelian group or a wholly geometry-independent reasoning benchmark. It tests whether the noncommutative latent architecture can help on a structurally different multiplication-like task. Keep its labels separate from B-nc; do not multitask, share trained parameters between tasks, or feed the target coordinates to the encoder.

The full input universe contains 15,625 ordered pairs. The exact target functions are available only in the dataset construction and analysis/oracle code. Include deterministic known-coordinate oracle checks for all three tasks. For B-nc, verify an exact H3 solution analytically or numerically using `(sqrt(2)*x, sqrt(2)*y, z, 0, 0)` and zero residual branches, with nearest-integer linear categorical heads. This is a sanity check, not an initialization or trained condition. Check reversal identities: B-add and B-sym are symmetric; B-nc changes its central label for exactly those pairs with a nonzero alternating bilinear term.

### 3.1 Independent paired panels and splits

One independent panel comprises a fresh vocabulary permutation, a fresh grouped pair partition, and a fresh initialization/minibatch seed. Generate 48 panels before inspecting any study outcomes. For reproducibility use a `numpy.random.SeedSequence` master entropy `24121102` and spawn 48 children; each child spawns three substreams, each yielding one uint32 seed for vocabulary, partition, and training respectively. Record the exact resolved integer seeds and library versions in the frozen plan. Detect collisions within each seed category and against previous Branch B's corresponding seeds; deterministically advance the offending substream and document if needed. Use the same panel's vocabulary, split and training seed across all twelve task/arm combinations. No initialization, split, or seed is chosen using model performance. Use independent diagnostic/sampling streams derived from the recorded training seed. A panel is the unit of inference, not an individual held-out pair.

Use the original grouped partition logic (approximately 65%/17.5%/17.5%, reversed ordered pairs stay in the same partition). Adapt its deterministic seeded training-coverage pass to include B-sym's component classes. Verify that every component label observed anywhere for each task appears in training, every input token appears in both roles in training, and all ordered pairs are assigned exactly once. If necessary, make deterministic coverage adjustments before the protocol freezes; do not use model scores. Record exact split sizes, class frequencies, missing rare classes in validation/test, coverage groups and hashes. The same partition must be used by all tasks within a panel. Do not require the exact same train count across independently generated panels; report actual counts.

Validation may be used only for checkpoint selection and prespecified diagnostics. Test labels must remain inaccessible to training, pilots, model selection, and stopping decisions; computing them once for deterministic partition coverage is allowed, but do not expose test performance. No panel is to be discarded because its results are unfavorable. If there are duplicate partitions or vocabulary permutations, detect and resolve them prior to training. All comparisons remain paired within panels; do not pool examples as if they were independent training replicates.

## 4. Frozen training schedule and run count

| Setting | Value |
|---|---|
| Dimension | 5 |
| Width / residual blocks | 128 / 3 |
| Batch size | 256 |
| Backbone and embedding Adam learning rate | 0.003 constant |
| Adam betas / epsilon | (0.9, 0.999) / 1e-8 |
| Weight decay | 0 for every parameter |
| Gradient clipping | None |
| Precision | FP32 reference; AMP and TF32 disabled |
| Main horizon | 30,000 successful optimizer updates |
| Train/validation logs | Step 0, every 200 steps, terminal |
| Milestones | 0, 1k, 3k, 5k, 10k, 20k, 30k |
| Tasks | 3 |
| Factorial arms | 4 |
| Independent panels | 48 |
| Main runs | **576 = 3 x 4 x 48** |

Each main run processes exactly 7,680,000 sampled training examples, counting repetitions. Reuse the original shuffled-full-batch sampler, with its deterministic tail dropping. Match optimizer steps and sample exposure, not nominal FLOPs. Log estimated training FLOPs, measured training time, end-to-end time, memory, and throughput. Report accelerator/CPU utilization and the degree of concurrency. The main budget is 17,280,000 optimizer updates, excluding pilots and optional diagnostics. Run no unapproved extension.

The panel count is a design choice for a bounded follow-up. The previous H3xR2 versus R5 pointwise interval implies a paired standard deviation of approximately 0.165 nats/component across its 12 seeds. If that variation carried over to 48 independent panels, the nominal standard error would be about 0.024 and a two-sided 95% interval would have half-width about 0.048. This is only a planning approximation: fresh data partitions may change the variance. It is not a promise of statistical power. In particular, if the true gain is close to the previously observed 0.059, this study is unlikely to establish a gain strictly exceeding 0.05; a much larger study would be needed for that distinction. Do not inflate the sample size after looking at significance, or weaken the practical threshold. Treat estimates and uncertainty as the main output.

### 4.1 Pre-freeze tests and pilot

Before the study, inspect the available host and accelerator, verify the authorized resource allocation and use an approved machine. Do not assume access to `willbanks`. Use a small pilot with separate seeds/data from the 48 study panels, including all four arms on each task. Pilot for 1,200 updates, run validation only, and choose execution concurrency based on numerical correctness, throughput and memory, not task rankings. Validate the batch order and optimizer replay against independent eager execution. If CUDA graph or parallel execution cannot reproduce the intended updates, fall back to the verified eager path and report the change. Freeze all study configurations, plan, source revision/hashes, data and RNG fingerprints, backend, pilot result and execution commands before launching the 576 runs.

Do not alter hyperparameters based on pilot performance. An actual implementation bug may be corrected before freezing, with a record. If hardware limits prevent the full run, report the blocker and all completed panel/arm counts; do not selectively drop arms. Any partial tranche must contain all twelve task/arm combinations per panel. Never inspect main test performance to choose whether to execute the next tranche.

## 5. Required correctness tests

Reuse and extend `tests/test_phase2_b.py` in a separate test module. At minimum:

1. Heisenberg group identity, associativity, inverse, central bracket and matrix/reference consistency in FP64; verify the additive degeneration exactly or within stated tolerance.
2. Check the analytic left-gradient formula against autograd on `g star exp(delta)` at zero and centered finite differences for nonzero random states and directions. Include gradients with nonzero central component and extra abelian coordinates.
3. With the bracket identically zero, left-trivialized Adam equals dense ordinary Adam on matched initial weights and batches (full multi-step trajectory and moments, including unused embedding rows).
4. B00 and B11 match the original Branch B reference for corresponding weights, batches, forward outputs, gradients and one or more optimizer updates. Test historical configuration compatibility, without changing historical files.
5. All four arms have identical initialization tensors and parameter counts, and the intended forward/optimizer laws actually differ independently. In particular, compare B01 and B00 at equal weights before the first update (identical forward predictions), and B10 and B11 (identical forward predictions), then verify the correct optimizer-specific update against a reference. Confirm B10 is not silently given intrinsic Adam and B01 is not silently given Heisenberg forward computation.
6. Data labels, offsets, head sizes, oracle predictions, reversal properties, coverage, disjoint grouped splits, and deterministic regeneration. Test-label access is prohibited in the training controller.
7. No accidental extra updates, shared optimizer state, leaked RNG stream or parameter updates during evaluation. Verify update counters and nonfinite checks. Test eager versus optimized execution and concurrent independent trajectories as applicable.
8. Exact same-backend interrupted/resumed versus uninterrupted trajectory for each factorial arm, including model tensors, both types of Adam state, sampler cursor, logging and best-validation selection. State actual tolerances and do not claim cross-device bitwise equivalence.
9. Statistical-analysis sanity checks on synthetic paired panels: signs, main effects, interaction, multiplicity adjustment, missing panels, and confidence intervals.

Save the correctness transcript. Do not begin the main study if a relevant mathematical or reproducibility test fails. Record known tolerances and numerical limitations.

## 6. Statistical analysis and decision rules

### 6.1 Primary replication endpoint

Terminal mean cross-entropy at 30,000 updates is the primary endpoint. Define `L_fo(i,T)` as the held-out mean cross-entropy for panel `i`, task `T` and arm with factor values `(f,o)`. The single prespecified primary contrast is B-nc:

$$
 \Delta_i=L_{00}(i,\mathrm{B\!\text{-}nc})-L_{11}(i,\mathrm{B\!\text{-}nc}).
$$

Positive values favor the full Heisenberg configuration. Report the mean paired gain, SD, standard error, two-sided 95% paired Student confidence interval, and all panel differences. Use a nonparametric paired bootstrap over whole independent panels (at least 10,000 resamples, recorded seed) as a sensitivity interval, not a replacement chosen after viewing the results. A one-sided exact sign test relative to 0.05 nats can be reported as a different estimand (median/sign probability), not as an inference on the mean.

Retain the previous practical threshold `epsilon=0.05` nats per component. A lower 95% confidence bound exceeding epsilon supports a practical gain; a lower bound above zero but not above epsilon supports a positive gain without establishing practical magnitude. An upper bound below epsilon excludes a gain of that magnitude under the interval assumptions; an upper bound below zero supports harm. Otherwise classify as inconclusive for the relevant threshold. Report both the zero and practical-threshold interpretations without collapsing them. The primary hypothesis was chosen using Attempt 1; the new independently generated panels provide the replication data. No new primary contrasts may be promoted post hoc.

### 6.2 Factorial estimands and transfer

For each task calculate these paired, panel-level quantities (positive main effects mean lower loss):

$$
 A_i=\tfrac12\big[(L_{00}-L_{10})+(L_{01}-L_{11})\big],
$$
$$
 O_i=\tfrac12\big[(L_{00}-L_{01})+(L_{10}-L_{11})\big],
$$
$$
 I_i=(L_{10}-L_{11})-(L_{00}-L_{01}).
$$

`A` is the average forward-algebra gain, `O` is the average optimizer gain, and `I` is the extra optimizer gain in the nonabelian forward condition relative to the additive condition (equivalently the extra algebra gain under intrinsic optimization). Positive interaction means complementarity on this loss-difference scale. Also report each simple effect `L00-L10`, `L01-L11`, `L00-L01`, and `L10-L11`; a main effect alone can hide opposite effects in different strata. Check the identity `A+O=L00-L11` panel by panel. Do not interpret `I` as a gain of an independently trained fifth architecture.

The prespecified secondary inferential family consists of nine factorial contrasts (three per task) and two full-versus-baseline transfer contrasts on B-add and B-sym, total 11. Report pointwise intervals plus simultaneous 95% Bonferroni-adjusted paired Student intervals across these 11 contrasts. The four simple effects per task are descriptive, with pointwise intervals explicitly labeled exploratory. Bootstrap the whole panel jointly across all its arms and tasks for any sensitivity estimates; do not independently resample seeds or examples within arms. Interpret interaction with its sign, uncertainty and simple effects; the practical threshold is defined for performance gains, not automatically for interactions.

Report joint accuracy and all component accuracies, especially the central component, paired accuracy differences, fraction of panels reaching 50%, 80%, 90%, 95% and 99% joint accuracy, median/range, and per-panel scatter. Report B-nc reversal-sensitive joint and central accuracy on the predeclared subset where the target changes under operand reversal. For B-add/B-sym report prediction reversal consistency as a symmetry diagnostic. These accuracy and subgroup analyses are secondary/descriptive, not substitutes for the primary loss endpoint.

The estimand averages over the joint distribution of new seeded data/vocabulary/initialization/sampling panels under the specified generator. This is stronger than uncertainty conditional on one historical split, but not evidence about unseen tasks or completely unseen vocabulary tokens. Do not claim independent replication across examples inside one model. If failures occur, document every failure and its arm/panel; report paired complete-case results with a clear changed estimand and sensitivity to attrition. Never invent missing metrics or replace failed seeds with favorable runs.

### 6.3 Checkpoint selection and efficiency

Train every main run through 30k, without early termination based on validation. Save the earliest minimum-full-validation-loss checkpoint from the common logging schedule, including initialization. Report both terminal and validation-selected test loss/accuracy once all main training is complete and checkpoint selections are frozen. A best-validation endpoint is not a substitute for the primary endpoint.

Report training and validation curves against updates, processed examples, cumulative estimated FLOPs, and training-only wall time. Evaluate time-to-first and time-to-sustained (three consecutive logged points) 80%, 90%, and 95% validation joint accuracy, including right-censoring at the horizon. Do not average only the successful runs; report attainment counts and censoring, and optionally a restricted mean time-to-attainment. Compare equal-time curves only within observed support, not by extrapolating beyond runs. Include a standardized batch-256 inference pilot using identical device, warmup and synchronization rules for all arms. Separate optimizer cost from forward cost where feasible. Additional tensor/kernel overhead is meaningful even when analytic FLOP differences are tiny.

## 7. Mechanistic interpretation

Perform diagnostics on frozen checkpoints; never use test metrics to adjust training. Include all panels for cheap diagnostics, and prespecify a bounded detailed-probe subset (first eight panels, plus best/median/worst validation-ranked panels within each arm and task, explicitly labeling the latter selected). Fit diagnostic probes on training data or training-only token subsets and evaluate on validation. Keep train and validation samples distinct. The test endpoint remains for predictive evaluation; any later test intervention is clearly labeled post-hoc and does not affect selection.

At checkpoints 0, 1k, 5k, 10k, 20k, 30k and the validation-selected endpoint, collect:

- Embedding norms, coordinate distributions, left-trivialized gradients, coordinate gradients, Adam moment norms, and magnitude of actual coordinate vs group-valued embedding updates.
- Fusion and per-layer residual bracket term distributions (RMS, quantiles, relative scale and sign); for O=1 also log the bracket contribution to the optimizer update separately. In additive forward arms, forward brackets are exactly absent; optionally compute hypothetical bracket values only as clearly labeled counterfactual diagnostics.
- Per-layer state norms, Jacobian singular values/norms on fixed representative examples, and classification margins and per-component logit scales. Do not equate Euclidean coordinate distances with intrinsic Riemannian distances on H3xR2.
- Affine alignment of each embedding table with ground-truth vocabulary coordinates, using held-out probe tokens for evaluation. All vocabulary tokens are available as categorical inputs during ordinary study training: held-out *probe* tokens are not unseen training vocabulary.
- For B-nc, compare learned fusion bracket values against the ground-truth alternating bilinear term, permitting a fitted scale/offset learned on training pairs; report correlations and residual errors on validation. For B-sym, compare the analogous symmetric bilinear term. Also probe whether the final central logit computation depends on the bracket features beyond additive coordinates. Correlation is not proof of an algorithm or a causal training advantage.

### 7.1 Frozen-weight interventions

On trained F=1 networks, evaluate four inference variants with identical frozen weights and the same examples:

| Intervention | Fusion bracket | Residual brackets |
|---|---|---|
| Native | on | on |
| Remove fusion only | off | on |
| Remove residuals only | on | off |
| Remove all | off | off |

Report the loss increase, joint/component accuracy decrease, prediction agreement and per-layer effects. Evaluate individual residual-block removal as an optional cheap diagnostic; do not retrain. Use the same probes for both O=0 and O=1 so we can compare learned reliance on group operations. F=0 must be unchanged by disabling already absent brackets, as a negative control. A large ablation effect establishes reliance by the trained model, not that training with brackets is better than training without them. The factorial training contrasts address the latter question.

For a few prespecified paired panels, visualize the evolution of central-coordinate learning and the relationship between optimizer update size and validation performance. Do not present selected successes as representative without showing the full distributions. Distinguish evidence from conjecture about the previous low-performing seeds.

## 8. Artifacts, checkpointing and reproducibility

Place new implementation in a separate namespace, e.g. `toroidal/phase2/b/attempt2/`, `configs/phase2/b/attempt2/`, `results/phase2/b/attempt2/`, `notes/phase2/b/attempt2/`. Keep the original Phase II Branch B artifacts intact. Use an independent output root on approved durable storage; do not commit large binaries to GitHub. Add exact launch, status, resume and analysis commands in the README or implementation note. Do not rewrite the old frozen manifests.

Save step-zero, every milestone in section 4, terminal, and earliest best-validation checkpoint for **every** run. Every checkpoint must contain the complete persistent model state, all Adam first/second moments and step counters, RNG states or reproducible immutable streams with cursor and hash, next batch cursor, panel/config identity, forward and optimizer flags, current metrics and best-validation state. Include any temporary increment states necessary for exact replay; document which are reset by construction. Preserve interrupted attempts and checkpoint provenance; deduplicate identical milestone/best/terminal roles when practical. Use atomic writes and a portable index with relative paths, file sizes, SHA-256 hashes, update counts, roles and resume availability. Audit model and optimizer states before declaring a run complete. Provide an SCP/tar export command and an archive manifest for independent analysis. Checkpoints must not be discarded simply because a run performed poorly.

Deliver:

- Frozen protocol, resolved panel seed table, split/vocabulary hashes and class-count tables, run plan, source revision/hashes, actual commands, environment, pilot results and deviations.
- Correctness test transcript and implementation note, including precise factor routing and reference-versus-optimized execution tests.
- Run-level terminal and selected metrics, paired panel data, contrasts and uncertainty intervals in machine-readable CSV/JSON; train/validation curves; resource measurements and failure/status table.
- Mechanistic diagnostic tables/arrays, figures and intervention results, with paths and formats documented.
- Complete indexed checkpoint/log archive on durable storage.
- `REPORT-PHASE2-B-ATTEMPT2.md` and a short scientific note under `notes/phase2/b/attempt2/`, including all outcomes, limitations and next-step recommendations.

Required figures: four-arm endpoint and paired-difference plots per task; factorial main-effect/interaction intervals and simple-effect plots; per-panel accuracy scatter and attainment distribution; central versus other component accuracy; step-, compute- and time-aligned learning curves; native versus bracket-removal results; training/inference cost; representative mechanism trajectories with selection criteria disclosed.

## 9. Execution order and stopping policy

1. Inspect the existing `phase2b` branch and preserve the original experiments. Implement the new task, independent panel generator, four-arm flags, statistical analysis and artifact format without changing prior behavior.
2. Run the correctness tests, then the independent validation-only hardware pilot. Freeze the resolved protocol, 576-run plan and immutable data/seed fingerprints.
3. Execute all main panels using independent paired initializations and minibatch sequences. Monitor infrastructure correctness, finite gradients and resource availability only. Do not modify the protocol based on accuracy or emerging rankings.
4. Complete the training and validation-based selections. Audit the run inventory and only then evaluate the test endpoints. Perform the preregistered analysis and frozen-weight diagnostics; label extra findings exploratory.
5. Publish the reports and durable archive index. Stop after this follow-up. Do not automatically expand widths, horizons, dimensions, groups, tasks or numbers of panels. Any continuation, optimized kernel project, transformer implementation or new follow-up needs separate authorization.

## 10. Interpretation

A replicated full-configuration gain on B-nc would support a task-specific instance of LGLRH for this model family and protocol. A positive algebra main effect, particularly if present under both optimizers, would suggest that the explicit bilinear primitive is useful; a positive optimizer main effect would suggest that update geometry matters independently; a meaningful interaction would suggest that these two mechanisms are coupled. The hybrid arms are essential for this distinction. None of these outcomes alone establishes superiority of arbitrary Lie groups.

If B-sym also benefits, this would be evidence of transfer beyond the particular alternating ground-truth law, although it is still a synthetic bilinear benchmark. If B-add saturates, report the ceiling rather than claiming a strong equivalence theorem. If the full configuration improves loss but has higher wall-clock cost, distinguish learning/sample efficiency from practical throughput. If the replication remains inconclusive, state the uncertainty and do not claim that the earlier result was either established or disproved. If the observed gains disappear, report that explicitly and consider closing this particular line of Branch B work. The research program is finite: avoid repeated attempts merely to obtain significance.

The aim is to understand whether the noncommutative law, intrinsic optimizer, or neither actually improves learning, and to preserve enough evidence for others to assess that conclusion.
