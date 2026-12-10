# Mixed Toroidal Latent Representation Hypothesis
## Phase I — Attempt 2: Dimension-dependent ablation with quotient-compatible Adam

**Status:** Experimental specification for implementation and execution; no new results are claimed.  
**Date:** 10 December 2026  
**Repository:** <https://github.com/plumsirawit/toroidal-ablation>  
**Predecessors:** `EXPERIMENT.md`, `PROTOCOL.md`, `REPORT.md`, `REPORT-d5.md`, and `notes/toroidal_ablation_phase_one.tex`.

## 1. Instructions to Codex

Read the predecessor documents and inspect the existing implementation, tests, configurations, analysis scripts, and results before making changes. Treat this specification as authoritative for Attempt 2 if it differs from Attempt 1. Preserve the original implementation's behavior for the existing experiment configurations, and preserve all Attempt 1 results, reports, and provenance. Do not overwrite them.

Implement a reproducible, configurable fixed-step study, test the mathematical invariants, run a short hardware and correctness pilot, freeze the actual protocol in a manifest, execute the study, and report all results, favorable or unfavorable. Do not optimize the experiment to make the toroidal models win. Do not introduce extra architectural or task-specific inductive biases. No transformer implementation, evolution strategies, EGGROLL, auxiliary geometric loss, or new group-homomorphic layers are requested.

If a required resource is unavailable, preserve the plan and report the blocker, completed runs, and exact resumption commands. Do not silently change the budget, grid, seed count, or primary outcome. Record any unavoidable deviation with its reason, timing, and affected runs.

## 2. Research question and motivation

For integers `d >= 1` and `0 <= k <= d`, let

$$X_{d,k}=\mathbb R^{d-k}\times(\mathbb R/\mathbb Z)^k.$$

Use the circumference-one flat product metric. A lifted numerical representation has `d` real coordinates, of which the last `k` are interpreted modulo one. Use the same task-specific cross-entropy objective as Attempt 1.

For a fixed task distribution, architecture family, training protocol, intrinsic dimension `d`, and number of optimizer updates `T`, let

$$R_{d,T}(k)=\mathbb E_{\mathrm{training}}\mathbb E_{(a,b)\sim\mu}\big[\ell(f_{\widehat\theta_{d,k,T}}(a,b),y(a,b))\big].$$

The MTLRH remains the claim that for the specified setting, there is some `k > 0` with `R_{d,T}(k) < R_{d,T}(0)`. The fully toroidal endpoint is eligible. An interior optimum is interesting but not required. The experiment estimates risk for a particular fixed-step protocol; it does not establish a global optimum over all architectures or optimizers.

Attempt 1 found strong generalization failures at large toroidal proportions on modular addition, a supported ordinary-addition benefit at `d=32, k=8`, and an inconclusive but promising modular-addition result at `d=5, k=1`. It also revealed large seed dependence and sensitivity to the stopping point. Attempt 2 corrects representative-dependent embedding weight decay, standardizes training exposure, and expands the dimension grid without giving the model arithmetic-specific inputs or algebraic constraints.

The author also reports the following preliminary `d=k=1` trials. These are user-reported observations, not results independently reproduced in the repository; their seed count, stopping point, and other protocol details are not specified here.

| Phase initialization | Learning rate | Train accuracy | Validation accuracy |
|---|---:|---:|---:|
| Gaussian | 0.003 | 11.3% | 8.2% |
| Gaussian | 0.0003 | 2.4% | 0.8% |
| Uniform | 0.003 | 5.5% | 4.1% |
| Uniform | 0.0003 | 2.4% | 1.0% |

These motivate a targeted initialization/learning-rate diagnostic, not a conclusion that a circle cannot represent or learn modular addition. The uniform random classifier reference for 97 classes is about 1.03% accuracy and `ln(97) = 4.575` nats of loss. The table alone does not identify whether the failure is due to the optimization landscape, decoder, residual processing, or insufficient training.

## 3. Non-negotiable architecture

Reuse `toroidal/model.py` and the Attempt 1 architecture. The only main-study changes are the optimizer, fixed-step scheduling, dimension grid, and logging/evaluation. Use two independent learned categorical embedding tables, each of shape `97 x d`:

$$z_0=E_a[a]+E_b[b]\in\mathbb R^d.$$

This is lifted intrinsic group addition after applying the quotient map. Do not replace the embeddings with numerical scalar inputs, share the two tables, supply ordinal or periodic features of the token IDs, pretrain the embeddings, or initialize them to an arithmetic solution. Input IDs are categorical indices only.

For `z=(u,v)` with `u` real and `v` periodic, define

$$\phi(t)=\frac1{2\pi}(\cos(2\pi t),\sin(2\pi t)),\qquad \Psi_k(z)=(u,\phi(v_1),\ldots,\phi(v_k)).$$

Use the exact original coordinate order and feature scale. The feature dimension is `d+k`, while the latent dimension remains `d`. The `k=0` feature map is the identity.

Use three lifted residual blocks:

$$z_{\ell+1}=z_\ell+W_{\ell,2}\operatorname{ReLU}(W_{\ell,1}\Psi_k(z_\ell)+b_{\ell,1})+b_{\ell,2}.$$

Each block has input width `d+k`, hidden width `w`, and output width `d`. Use the original linear classifier `W_out Psi_k(z_L) + b_out`, with `C=97` or `C=193` logits. No normalization, extra harmonics, learned circumference, special decoder temperatures, or changes to the residual architecture. No modulo is needed in the forward or training path: use the lifted coordinates and existing periodic features. If numerical precision becomes an issue, report it; do not silently introduce wrapping or alter the algorithm.

For `m` in the lattice `{0}^{d-k} x Z^k`, verify in exact mathematical form that `Psi_k(z+m)=Psi_k(z)`, each lifted residual block satisfies `P(z+m)=P(z)+m`, and the downstream logits are invariant. Floating point tests must use reasonable tolerances and modest shifts.

### 3.1 Parameter matching

Retain the original width-matching rule separately within each `(d, task)`, anchored at Euclidean hidden width `w0=128` and depth `L=3`:

$$P(d,k,w,C)=194d+L[w(2d+k+1)+d]+C(d+k+1).$$

Choose the nearest positive integer width using the existing `matching_width` function. Verify analytical counts against actual trainable tensors. Before training, export the full plan of widths, parameter counts, relative mismatches and estimated FLOPs per step. Report rounding and any substantial mismatches; do not silently change the architecture. No claim of matched parameter count across different `d` or across the two tasks is intended.

### 3.2 Main initialization

Retain Attempt 1's Gaussian initialization exactly:

- Both embedding tables: independent centered Gaussian entries, standard deviation `1/(2*pi*sqrt(2))`.
- Residual input weights: centered Gaussian, standard deviation `sqrt(2/d)`.
- Residual output weights: centered Gaussian, standard deviation `0.25/sqrt(L*w)`.
- Classifier weights: centered Gaussian, standard deviation `1/sqrt(d)`.
- All biases initially zero.

Preserve separate deterministic random streams for initialization and batch order. Within each paired seed the sampler must produce exactly the same sequence of batches for every `k` and `d` on the same split. Parameter draws need not match entry by entry when tensor shapes differ. No initialization may use label information or the operand IDs as numerical values.

The Gaussian distribution on a lifted phase induces a wrapped Gaussian on the torus. The uniform alternative in section 8 is a separate diagnostic. Do not choose the main initializer based on this diagnostic's outcome.

## 4. Data and loss

Reuse `toroidal/data.py` unchanged for the main experiment:

- Inputs: ordered pairs `(a,b)` of categorical IDs from `0,...,96` (9,409 pairs).
- Modular addition: label `(a+b) mod 97`, 97 classes.
- Ordinary addition: label `a+b`, 193 classes.
- Categorical cross-entropy on logits, averaged per example, in natural-log units.
- Reuse Attempt 1's split seed `61297` (6,112 training, 1,649 validation, 1,648 test pairs). Verify the split hash against Attempt 1. Keep reversed operand pairs in the same partition and preserve training coverage of every output class.
- Both tasks use the same pair split and batch size 256. Shuffle training examples without replacement within each permutation and drop the last incomplete batch, as before. This gives 23 full batches per pass through the shuffled training set; use the same sampler algorithm throughout.

This is a **diagnostic/exploratory reuse** of the original split and seeds. The original test results informed the design. Do not describe Attempt 2 on this split as an independent confirmation. Do not consult test metrics during training, pilot calibration, checkpoint selection, or parameter adjustment. An independent confirmation requires a separately frozen follow-up on fresh prespecified splits and seeds. Do not automatically add such a follow-up to this run.

## 5. Main geometry grid

Sweep all `k` for `d <= 32` at the specified dimensions and a selected grid for `d=100`:

| d | k values | Count |
|---:|---|---:|
| 1 | 0, 1 | 2 |
| 2 | 0, 1, 2 | 3 |
| 3 | 0, 1, 2, 3 | 4 |
| 5 | 0, 1, 2, 3, 4, 5 | 6 |
| 32 | Every integer 0 through 32 | 33 |
| 100 | 0, 1, 2, 3, 5, 10, 20, 25, 32, 50, 75, 90, 95, 99, 100 | 15 |
| Total | | 63 |

Use the original eight paired seeds: `52, 79, 126, 253, 421, 608, 715, 992`.

Main study: 63 geometries x 2 tasks x 8 seeds = **1,008 training runs**. Do not infer untested `k` values at `d=100`; this is a sampled grid, not a full enumeration. Each dimension has its own Euclidean baseline. Use absolute `k` and proportion `k/d` in analysis. Do not infer an asymptotic scaling law from six dimensions.

## 6. Optimizer and fixed-step training protocol

Use `torch.optim.Adam` with no weight decay for **all** parameters and geometries, including `k=0`. Use no parameter regularization, auxiliary loss, gradient clipping, or custom optimizer.

| Setting | Main-study value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.003, constant |
| Betas | (0.9, 0.999) |
| Epsilon | 1e-8 |
| Weight decay | 0.0 |
| Batch size | 256 |
| Optimizer updates per run | 30,000 |
| Schedule | None |
| Precision | FP32; no AMP or TF32 for the reference study |
| Device | Prefer available CUDA GPU on the designated compute host |
| Log/evaluate train and validation | Step 0, every 200 steps, and terminal step |
| Additional progress checkpoints | Steps 1,000; 3,000; 5,000; 10,000; 20,000; 30,000 |

`T=30,000` is a proposed protocol choice, not a theoretically justified convergence time. It is close to the number of steps the smaller Attempt 1 models received and substantially longer than the roughly 4,000–4,600 steps at `d=32`. Every configuration must receive exactly `T` successful optimizer updates and `T*256` sampled training examples, counting repeats. Early stopping is **not** used to terminate training; validation selection is a reporting endpoint only. Do not implement a FLOP-based stopping rule. Compute remains a measured quantity, not a control variable. An interrupted run must resume exactly or be restarted, with its history and status recorded; an optimizer step must not be counted twice.

### 6.1 Why Adam

For a directly trainable periodic embedding entry `v`, the task objective is invariant under `v -> v+m` for integer `m`. Its gradient and Adam moment states are likewise invariant when the optimizer states are initialized identically. Thus Adam without weight decay preserves the representative difference in exact arithmetic. AdamW's decay term instead changes `m` to `(1-eta*lambda)m`, which is generally not an integer. We remove decay from every geometry for a uniform protocol, not because it has been proven to cause the previous failures.

This argument concerns shifts of directly periodic embedding parameters; arbitrary real-valued MLP weights are not toroidal points. Adam is coordinate-adaptive, not ordinary Riemannian gradient descent, but it is compatible with these flat lattice translations. Removing decay may also remove useful regularization; interpret performance accordingly.

### 6.2 Hardware and cost

The author reports approximately 45 TFLOPS FP32 empirical GEMM throughput on the available machine (referred to previously as `willbanks`, and as `wellbanks` in the latest message). Verify the actual hostname, accelerator, available memory, scheduler constraints and software environment; do not assume peak GEMM throughput is achieved by these tiny models.

Run a short train/validation-only pilot covering at least `d=1,5,32,100`, with Euclidean and toroidal endpoints, on the available backend. Check numerical stability, iteration time, GPU utilization, memory, log/checkpoint overhead and CPU/GPU alternatives if appropriate. Choose execution batching/concurrency based on resource usage, not validation rankings. Keep the optimizer, model, learning rate, main step count and grid fixed. If using vectorized or concurrent execution, verify individual model/optimizer states, seeds and losses remain independent and equivalent to single-run reference behavior. Do not average gradients across independent models. Avoid excessive disk usage and frequent GPU synchronization outside designated evaluations.

At the default settings the main study contains 30.24 million optimizer updates in aggregate and 7.74144 billion sampled examples (including repetitions). These are not runtime estimates. Small-kernel launches, evaluation, checkpointing, and host overhead may dominate. Measure actual throughput and record estimated FLOPs and wall-clock training time separately. Use the original FLOP-counting convention updated/documented for Adam if needed; it is an analytical proxy, not measured device FLOPs. At equal steps, total computational costs differ across architectures.

If the available reservation cannot support the whole study, execute a deterministic partial grid first: all dimensions and both tasks, `k=0,1,d` (deduplicated) for each, all eight seeds, then remaining configurations. Record planned vs completed runs; do not declare final full-grid results from an incomplete run. Never silently reduce steps or seeds.

## 7. Correctness tests (required before the study)

Extend existing tests without breaking Attempt 1. Use a CPU double-precision reference for strict invariance tests and FP32/device-appropriate tolerances for runtime checks. Report actual tolerances and maximum observed errors.

1. Feature invariance and lifted residual equivariance under random modest integer shifts of periodic coordinates, including mixed, Euclidean and fully toroidal cases.
2. Downstream logit, loss and gradient invariance under those shifts. Include gradients with respect to latent coordinates and relevant network parameters.
3. **Full Adam trajectory test:** construct identical models and optimizer states; add an integer shift to selected periodic embedding entries in one model; run identical training batches for multiple updates; compare losses, logits, moment states, nonperiodic parameters, and periodic embeddings modulo integers. Differences should agree up to numerical tolerance. Test the original AdamW decay as an illustrative negative control in a unit test, not as a new main-study optimizer condition.
4. Cover `d=1,k=0`, `d=1,k=1`, at least one interior geometry, and `d=100,k=100`. Test shapes, parameter counts, finite forward/backward values and expected optimizer configuration.
5. Verify the same split and batch-order digests across geometries, training class coverage, absence of reversed-pair leakage, and no test data in the trainer. Verify deterministic resumption or restart policy.
6. Verify exact update count, checkpoint selection by validation only, and that metric aggregation weights every evaluation example correctly.
7. **Representational sanity check, not training:** instantiate an explicitly hand-set one-dimensional toroidal model for modular addition, with embedding phases `a/97`, `b/97`, zero residual corrections and cosine decoder scores. Verify all 9,409 pairs are classified correctly (choose adequate finite logit scale and precision); compute its loss and margins as a reference. Keep these weights strictly out of all learned-model initializations and training. Failure of the reference test indicates a code or numerical issue, not failure of the hypothesis.

Do not claim that finite tests prove the global mathematical invariants; they check implementation consistency with the algebraic identities.

## 8. Targeted initialization and learning-rate diagnostic

Keep this separate from the 63-geometry main sweep. It addresses the user-reported `d=k=1` trials without multiplying the main study or choosing a winning initializer for it.

Run a small paired factorial diagnostic for the **modular task only**, with `d=1`, `k in {0,1}`, the same eight seeds, identical architecture/width rules, fixed 30,000 steps, and zero-decay Adam:

- For `k=1`: original Gaussian versus independent uniform phases on `[-0.5,0.5)` for both operand embedding tables, crossed with learning rates `0.003` and `0.0003`.
- For `k=0`: original Gaussian embeddings with both learning rates. A uniform phase condition has no intrinsic meaning for the Euclidean baseline; do not create a new Euclidean initialization arm.
- Reuse the Gaussian/0.003 main-study runs for both `k` values (16 runs); do not count or train them twice.
- Uniform changes only periodic embedding initialization. The remaining weight initialization is identical in distribution; use separate seed streams so changing the initializer does not unnecessarily change the non-embedding weights in these comparisons.

This gives 48 total diagnostic seed-runs, of which 16 overlap the main sweep: **32 additional runs**, or **1,040 unique planned training runs** including the main study (excluding smoke tests). If using separate seed streams for the diagnostic, match the original main initialization of non-embedding weights exactly when reusing runs, e.g. initialize the complete original model, then replace only the selected phase entries using a separate seeded generator. Do not retune learning rates or increase steps for individual failed seeds.

A uniform phase distribution and a wrapped Gaussian are not moment-matched; any difference reflects the initialization policy as a whole. This experiment tests whether initial phase coverage and step size matter. It cannot by itself identify a unique cause of failure or prove that the circle cannot learn. Analyze the diagnostic separately and label its conclusions exploratory; if doing formal tests, adjust for its own family of contrasts.

## 9. Checkpointing and evaluation

Save a terminal checkpoint for every run and the checkpoint with the lowest full validation cross-entropy across the common logging schedule (including step 0). Break ties in favor of the earliest checkpoint. Save progress checkpoints at the fixed step milestones in section 6, together with train/validation metrics. If the best checkpoint is also terminal or a milestone, deduplicate files where practical. Use checkpoints sufficient for exact resumption or explicitly restart interrupted runs. Never choose a checkpoint based on test performance.

The **primary endpoint** is terminal test cross-entropy at step 30,000, matching the spirit of Attempt 1 while replacing compute matching with update matching. The **secondary endpoint** is test cross-entropy at the minimum-validation-loss checkpoint. Report accuracy at both endpoints. Retain both even if they disagree. Step-0 selection is legitimate and should be explicitly counted as a failure to improve validation loss; do not discard it.

Evaluate terminal and validation-selected test checkpoints only after the entire intended sweep (or separately labeled predeclared partial tranche) has finished training and the run manifest is frozen. Intermediate learning curves should use training and validation data, not test data. Do not use test accuracy to identify successful training candidates or extend their budgets.

For each logged point or relevant endpoint record:

- Training and validation cross-entropy and accuracy; endpoint test metrics.
- Optimizer steps and training examples processed.
- Estimated cumulative training FLOPs, training-only and end-to-end wall time, device memory and parameter count.
- Gradient norm (mean, maximum and nonfinite flags), optimizer/update norms if feasible.
- True-class logit margin `logit_y - max_{c != y}(logit_c)`; mean, median, selected quantiles, fraction positive, and optionally mean margin among correct predictions. Record logits' scale and classifier weight norms. Use the original feature scale; do not treat absolute margin as invariant to logit scaling.
- Per-layer real-coordinate RMS/norms, periodic feature norms, and wrapped phase distributions on a fixed deterministic diagnostic subset of training/validation examples. Distinguish lifted coordinate magnitude from intrinsic phase. These are diagnostics, never penalties.
- Best validation step, terminal/best validation difference, and full learning trajectories. A validation loss increase with falling training loss is evidence of overfitting/overconfidence, not necessarily optimization failure.

Keep metric evaluation outside the optimization budget and report overhead separately. Use vectorized evaluation and sensible storage formats. Persist the actual checkpoint tensors needed for later embedding analysis, not just summary CSVs.

## 10. Representation diagnostics

The aim is to learn whether categorical embeddings discover structure spontaneously. These analyses must not affect training, model selection or hyperparameters.

### 10.1 Periodic character coherence

For each operand embedding table and periodic coordinate `j`, with phases `v_a`, compute for each `r=0,...,96`:

$$C_j(r)=\left|\frac1{97}\sum_{a=0}^{96}\exp(2\pi i(v_a-ra/97))\right|.$$

Report the maximum over **nonzero** frequencies, its maximizing frequency, the full spectrum (or a machine-readable equivalent), and `C_j(0)` separately to detect phase collapse. Compute for both operand tables and compare their dominant frequencies. Coherence equals one for an exact affine character `v_a = r*a/97 + b (mod 1)`. High coherence in separate tables at different frequencies does not establish a common additive representation.

Use shuffled-token permutation nulls (e.g. 256 reproducibly seeded permutations per analyzed table, or a documented computationally equivalent calibration) to account for maximization across frequencies and coordinates. Analyze at initialization, selected progress checkpoints, and both evaluation endpoints. Report raw spectra and null-adjusted summaries; do not assume independent uniform phases when the initializer is Gaussian. Compare coherence to accuracy and loss across seeds. Absence of a high score does not rule out other distributed or nonlinear representations.

### 10.2 Euclidean Fourier structure

For each operand table, compute the discrete Fourier transform across the 97 token IDs, after centering each real embedding coordinate. Report normalized nonzero-frequency power, dominant frequencies, and zero-variance cases explicitly. Aggregate across coordinates as appropriate and also inspect coordinate-level results. A Fourier representation in a Euclidean model is a legitimate learned solution, not a failure of MTLRH's experimental setup. These diagnostics use numeric IDs only after training for interpretation.

### 10.3 Small-dimensional visualization and failure analysis

For `d=1,2,3`, visualize operand embeddings by token ID on real lines, circles, or fundamental domains of the torus/product. Use wrapped phases for toroidal plots and label axes and identified boundaries. Plot both tables. Show representative successful and unsuccessful runs chosen by a documented, validation-based rule (e.g. median, best and worst validation performers), or all seeds. Do not cherry-pick illustrative test winners.

Inspect the learned classifier and latent transformations for selected runs. Where feasible examine whether equal modular sums map to similar representations; use quotient-aware distances, and distinguish observations from explanations. Visualize initialization, learning progression and terminal phases. Do not infer actual learned algebraic homomorphisms solely from visual appearance or test accuracy.

## 11. Statistical analysis

Define seed-paired improvement for each task, dimension and nonzero tested `k`:

$$\Delta_{d,k,s}=L_{d,0,s}-L_{d,k,s}.$$

Use terminal test loss for the primary contrasts; positive means improvement over the matched Euclidean baseline. Report all eight paired differences, mean, standard deviation, median, and interval. Preserve the Attempt 1 practical threshold of `0.05` nats/example. Do not present a single favorable seed or the best of many `k` values as proof.

There are `(63-6)*2 = 114` main primary comparisons. Report two-sided pointwise 95% paired Student intervals for descriptive plots and simultaneous 95% intervals using a Bonferroni adjustment across all 114 primary comparisons (or a clearly documented equivalent familywise procedure fixed before examining results). For the complete grid, the Bonferroni critical quantile is `t_(7,1-0.05/(2*114))`. Report sensitivity using paired sign tests with Holm correction, noting these concern a median/sign contrast, not the mean. With eight pairs, the smallest attainable one-sided exact sign-test p-value is `1/256`; broad correction will limit power. Do not overinterpret absence of significance. If the study is incomplete, state the denominator and do not narrow the planned family post hoc to manufacture significance.

For a comparison, a simultaneous interval with lower bound above `0.05` supports a meaningful gain under the interval model; an upper bound below `0.05` excludes a gain of that size under the same assumptions. An interval spanning the threshold is inconclusive. An interval entirely below zero supports harm. Distinguish the mathematical strict-positive hypothesis from the practical threshold. Intervals quantify training-seed variability at one fixed split, assume independent paired seed differences and approximate normality for t intervals; they are not independent confirmatory evidence across data splits. Accuracy comparisons, best-validation endpoint contrasts, diagnostics, and cross-dimension comparisons are secondary/exploratory.

Report per-seed performance, including the fraction attaining prespecified accuracy thresholds (50%, 90%, 99%) as descriptive measures of failure and success. Do not assume a Gaussian distribution for visibly bimodal results. Report instability, nonfinite runs, and incomplete runs rather than deleting them; the estimand for completed runs must be clearly distinguished if any failures occur. Do not fabricate metrics for failed runs.

Compare Attempt 1 and Attempt 2 descriptively at shared geometries and seeds. Changes in optimizer and stopping rule are both present, so the difference cannot be attributed solely to removing weight decay. Where old logged validation curves permit, compare at common step counts; do not reconstruct unavailable test outcomes. A later independent matched-step AdamW control would be needed to isolate the optimizer's causal effect, but is not part of this specification.

## 12. Required outputs

Keep Attempt 2 artifacts in a distinct namespace, e.g. `configs/attempt2/`, `results/attempt2/`, `notes/attempt2/`, and a separate checkpoint/log output directory on durable storage. Preserve existing public outputs. Add new CLI/config options without breaking Attempt 1; retain the original FLOP-budget mode for reproducing prior runs. Make the stopping mode and optimizer explicit in every manifest. Update the README with exact commands and paths.

Deliver:

- Frozen protocol and resolved configs, with all decisions, hardware/software versions, source commit/hash, split hash, seeds, execution commands, and any deviations.
- Tested implementation and a machine-readable run plan (all 1,040 unique study runs, separately labeled main and diagnostic; smoke tests separate), with resume support and planned/actual status.
- Per-run terminal and best-validation results, raw train/validation curves, per-seed contrasts, parameter/FLOP/time/memory records, and diagnostic spectra in CSV/JSON or another documented portable format.
- Saved checkpoints (including optimizer state as necessary for resumption) and a durable location/index. Do not require committing large checkpoint binaries to GitHub; ensure the author can access them and reproduce the analysis.
- `REPORT-ATTEMPT2.md` and a concise scientific note in `notes/attempt2/` (Markdown or LaTeX), with plots, methods, findings, limitations and next-step recommendations. Include all configurations and negative results; separate main study from the targeted diagnostic.

Required figures:

1. Terminal test cross-entropy and accuracy versus `k` and `k/d`, faceted by task and `d`; include paired uncertainty and Euclidean baseline.
2. Gain relative to each within-dimension baseline, with pointwise and familywise intervals clearly distinguished.
3. Heatmap of observed gains over `(d,k)` or `(d,k/d)` with untested cells marked, not interpolated as data.
4. Train/validation curves versus optimizer steps (primary) and estimated cumulative FLOPs (secondary); provide all geometry curves in accessible supplementary outputs and readable selected comparisons in the report.
5. Terminal versus validation-selected results and per-seed scatter/paired plots.
6. Parameter count, estimated FLOPs, runtime, margins and relevant norm diagnostics.
7. Phase/embedding visualizations and coherence/Fourier analyses, including successes and failures; targeted initialization/learning-rate diagnostic plots.

## 13. Execution order and stopping decisions

1. Inspect repository and preserve Attempt 1 provenance; implement fixed-step and Adam support, configs, tests, logging and checkpoint selection.
2. Run correctness tests and the representational sanity check. Inspect hardware, run short validation-only smoke tests, and fix genuine implementation errors before freezing the study. Document bugs/fixes. Smoke runs must not determine the main learning rate or initializer.
3. Freeze the manifest, list all expected runs, check the arithmetic of the plan and resource needs, and record the precise code version. Execute the main grid and targeted diagnostic with independent output namespaces; shared runs are referenced rather than duplicated.
4. Complete training before test evaluation. Generate the complete results, figures and report, including explicit failures and limitations. Do not stop the study early merely because initial results are unfavorable.
5. Recommend (but do not automatically execute) an independent fresh-split confirmation if a robust advantage is found, or a further mechanistic investigation if not. Defer changes to the architecture, task encoding, geometry scale, group-aware layers, ES/EGGROLL and transformers until after this assessment.

The goal is to determine whether toroidal geometry helps under a fixed-step, categorical-input, quotient-compatible gradient training protocol, and to understand what is learned when it does or does not. A negative result under this protocol is scientifically useful; do not reinterpret it as a universal impossibility theorem.
