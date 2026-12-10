# Phase II — Branch B: Contractible nonabelian Lie group latent representations

**Priority 1 · Implementation protocol for Codex · Draft, 10 December 2026**

Read [PHASE2.md](PHASE2.md) first. The high-level mathematical reference is the LGLRHv1 research note (`lie_group_latent_representation.tex` / PDF if available). Preserve Phase I. Implement and execute only this branch when instructed; do not start A or C. All settings below are provisional before protocol freeze and mandatory thereafter unless a documented bug requires revision.

## B1. Question and scope

Test whether nonabelian latent computation and intrinsic optimization help when topology remains contractible. The first comparison is between additive Euclidean groups and real, simply connected, two-step nilpotent Heisenberg groups. Avoid compact groups, discrete homotopy matrices, degree search, general matrix exponentials, transformers, stochastic latent variables and custom losses in this initial branch.

A simply connected group need not be contractible. The selected Heisenberg groups are contractible with global exponential coordinates, so all continuous self-maps are homotopic and the degree-one obstruction from Phase I is absent. If `F:G→G` is continuous, `g⁻¹F(g)` has a continuous global logarithm; thus a residual `g exp(H(g))` with unrestricted continuous H can express F. An MLP of finite size is still restricted, and these facts do not guarantee trainability. The experiment tests noncommutative computation, not the removal of all optimization difficulties.

## B2. Exact mathematical representation

For `n≥1`, use the Heisenberg group in first-kind exponential coordinates `g=(x,y,z)`, `x,y∈R^n`, `z∈R`. Define

```
(x,y,z) ⋆ (a,b,c) = (x+a, y+b, z+c + 0.5*(x·b - y·a))
e = (0,0,0)
g^(-1) = (-x,-y,-z)
exp_G(ξ) = ξ  # identity only in these exponential coordinates
log_G(g) = g
[g,h]group = (0,0,x·b - y·a)
```

The Lie bracket in the standard basis is `[X_i,Y_j]=δ_ij Z`; other basis brackets vanish. For a mixed product with an additive factor, append ordinary coordinates and add them independently. The additive baseline has the same storage dimension with the bilinear term identically zero. Coordinate ordering must be frozen and recorded. Do not use the distinct second-kind matrix coordinates with the above first-kind formula.

Primary candidates:

| Intrinsic d | Groups |
|---:|---|
| 3 | `R^3`, `H_3(R)` |
| 5 | `R^5`, `H_3(R) × R^2`, `H_5(R)` |

Represent groups by d real numbers, not padded matrices. Use the inner product making the chosen Lie algebra coordinate basis orthonormal and extend by left translation. This is a specified left-invariant metric, not a universal canonical metric; the group exponential need not be the Riemannian exponential. The update uses the former as in LGLRHv1. Fix all structure constants to the above normalization; do not learn them or retune the metric to favor a group.

## B3. Matched architecture

Use two independently trainable categorical operand tables of shape `[V,d]`, shared vocabulary but role-specific parameters, as in Phase I. Do not tie the role tables: addition of tied tables in the Euclidean control would be commutative and make order-sensitive tasks impossible. Both groups must have equal access to operand order. Do not feed actual coordinates, class ordering, group generators or true multiplication formulas to the trainable MLPs.

Initialize each table by the same independently seeded centered Gaussian law in the specified coordinates, standard deviation `1/(2π√2)` as in Phase I. Store the entries as persistent group elements. The latent input is the ordered group product:

```
z0 = E_left[token_a] ⋆ E_right[token_b]
z_{l+1} = z_l ⋆ exp_G(H_l(z_l))
H_l = Linear(w,d) ◦ ReLU ◦ Linear(d,w)  # apply input linear first
logits = [Linear(d,C_j)(z_L) for j in output_components]
```

Use `L=3`, `w=128`, same shapes in every group at fixed d/task, no normalization, dropout or auxiliary penalties. Use the original Phase I residual initialization: first weight std `sqrt(2/d)`, second std `0.25/sqrt(L*w)`, decoder std `1/sqrt(d)`, zero biases. For an additive group these are exactly the ordinary additive encoder fusion and residual block. Parameter counts match exactly by construction (including embeddings and the same output heads), but group arithmetic and optimizer costs differ. No learned hidden expansion specific to a group. Intermediate MLP computations are Euclidean; the residual stream lives in G. For nonabelian groups use multiplication in the displayed order in every layer.

The decoder predicts independent categorical distributions for the three target coordinates (not a jointly factorized loss disguised as one joint classifier). Use mean of the three per-coordinate cross-entropies and report exact joint triple accuracy as well as each coordinate's accuracy. Do not interpret coordinate-wise accuracy as full multiplication accuracy. Do not use a direct group-valued target loss in this initial categorical study.

## B4. Intrinsic Adam for directly trainable embeddings

Keep ordinary real-valued MLP and decoder parameters on `torch.optim.Adam`, zero weight decay. For each group-table entry g, compute the derivative of the loss with respect to a temporary left-trivialized perturbation `δ` at zero, using `g ⋆ exp(δ)` in the forward pass. With an orthonormal Lie algebra basis this derivative is the left-trivialized Riemannian gradient. Do not update intermediate activations independently. Do not perform naive coordinatewise Adam directly on the stored group coordinates in the main arm. Although `exp` is the identity in our storage coordinates, the *parameter update* is group multiplication, not addition.

An equivalent efficient implementation may autodifferentiate with respect to stored coordinates and convert the resulting gradient analytically. If the Euclidean coordinate gradient is `(p,q,r)` at `(x,y,z)`, then the left-trivialized covector/vector is

```
ξ = (p - 0.5*y*r, q + 0.5*x*r, r)
```

For additive factors copy their ordinary gradients. Use the gradient of the full minibatch loss, accumulating all occurrences of a token before updating once. Treat unused rows exactly as dense Adam would (moments decay and previous momentum may move them); do not silently use sparse Adam. Evaluate this conversion at the pre-update state. Store independent first and second moments for each row and coordinate in the fixed Lie algebra basis, including bias correction, and use the global successful update count.

```
M = β1*M + (1-β1)*ξ
V = β2*V + (1-β2)*ξ⊙ξ
u = -lr*(M/(1-β1^t))/(sqrt(V/(1-β2^t)) + eps)
g_new = g ⋆ exp_G(u)
```

Use `β1=.9`, `β2=.999`, `eps=1e-8`, no decay, and no clipping in the reference. Moments are identified by left translation, not parallel transport. This is an Adam-like intrinsic update relative to the chosen basis, not a claim of basis-independent Riemannian Adam. Keep optimizer counters and packet semantics identical to ordinary Adam. If using the analytic conversion, verify against the temporary-perturbation AD implementation before training. Perform update under `no_grad` and preserve the parameter identity used by the optimizer. At zero bracket the complete method must numerically reduce to dense ordinary Adam for identical initial states and gradients. Do not accidentally apply both ordinary Adam and intrinsic Adam to the same embedding tensor.

## B5. Datasets: categorical ordered products and matched control

Let the token vocabulary be a fixed bijection from the 125 triples `(a,b,c) ∈ {-2,-1,0,1,2}^3` to integer IDs; randomly permute IDs with independent vocabulary seed `241210`. Only these IDs enter the encoder. Targets are also categorical, with per-coordinate class maps recorded. Generate all 15,625 ordered pairs, then create a common train/val/test split of unordered pair groups (diagonal groups have one member), so neither orientation leaks into another split. Reserve at least one group for each observed output-coordinate class in both tasks in the training set; choose deterministic coverage groups and document class frequencies. Split remaining groups randomly to approximate 65/17.5/17.5% overall using split seed `240611`. Use the same pair IDs across both tasks. Do not require symmetry of the labels when grouping reverse pairs. Do not put validation/test pairs in training merely to force balance; rare classes may be train-only, which must be reported.

**Task B-add:** given IDs for `(a,b,c)` and `(a',b',c')`, predict `(a+a', b+b', c+c')`. All coordinates range from -4 to 4.

**Task B-nc:** predict `(a+a', b+b', c+c'+ab'-ba')`. First two coordinates range -4 to 4 and the last -12 to 12. These are exact integer labels. This operation is the real Heisenberg product in scaled central coordinates (use latent z=c/2 and multiply the central result by 2). In other words, the product of `(a,b,c/2)` and `(a',b',c'/2)` has central coordinate `(c+c'+ab'-ba')/2`. Use no modular reduction. This finite vocabulary is a sampled subset of a real group, not a finite nontrivial subgroup of the torsion-free real Heisenberg group.

The benchmark is intentionally group-matched but not a proof of general usefulness. Both tasks use both groups. Verify the order-sensitive task has noncommuting pairs and report reversal accuracy separately for pairs with different outputs. Role-specific tables make the Euclidean baseline order-aware; they do not guarantee its practical ability to recover bilinear interactions. Provide a separate oracle using known coordinates (not a trained result) to verify labels and that the matching group/linear class heads can represent exact answers, e.g. logits `λ(2c z-c²)` with appropriate scale and class centers. At d=5, embed rank-one Heisenberg coordinates into the first bracket pair and center of H5 or H3×R², with other coordinates zero. For B-add, the additive oracle is exact. Include a train-only memorization sanity check on a small subset for every group. Oracle parameters must never initialize the main runs.

## B6. Initial grid and training

| Setting | Value |
|---|---|
| Tasks | B-add, B-nc |
| Dimensions and groups | Five candidates in B2 |
| Paired seeds | 12 fresh seeds: 1103, 1129, 1151, 1187, 1223, 1277, 1301, 1327, 1361, 1409, 1453, 1483 |
| Main runs | 5 groups × 2 tasks × 12 = 120 |
| Batch size | 256 |
| Updates | 30,000; fixed constant LR 0.003 |
| Validation/logging | step 0, every 200 updates, terminal |
| Checkpoints | 0, 1k, 3k, 5k, 10k, 20k, 30k and earliest best validation |
| Precision | FP32, AMP and TF32 disabled in reference; FP64 correctness probes |

Shuffle full batches without replacement, discard final incomplete batch as in Phase I. Pair the sampler across groups within task/dimension. Pilot only for correctness, memory and throughput. Freeze after pilot, not based on favorable validation rankings. GPU acceleration may batch/parallelize independent seeds only after trajectory-equivalence checks. Report training and evaluation overhead separately. Run all 120 once before opening test results.

**Bounded diagnostics, not part of the primary grid:** (1) if the reference models have mean joint train accuracy below 80% in either task, or the Euclidean mean joint validation accuracy is below 50%, run a single capacity/horizon check on that task at d=3, both R3 and H3, first four main seeds, L=3/w=512, 30k updates and continuation of those same runs to 100k; also continue the four corresponding existing w=128 runs when optimizer state permits. This is a maximum of 16 new trajectories across both tasks plus matched continuations, evaluated with validation only until the diagnostic cohort is frozen. Do not rescue only the worse group. (2) If specifically authorized, for d=3 H3, compare identical forward architecture with coordinatewise zero-decay Adam instead of intrinsic Adam on both tasks, first four seeds (8 diagnostic runs). This violates the main intrinsic-update requirement by design and is a diagnostic for attribution, not an LGLRH arm. (3) A rank-two task on actual rank-two tuples, or a stronger order-aware Euclidean fusion architecture, is a proposed later extension, not a requirement now. A comparison based on a weak baseline must be labeled accordingly.

## B7. Verification before training

- FP64 tests of identity, inverse, associativity, Lie bracket/commutator, exp/log, central product and a noncommuting example; compare a small n=1 sample to the standard upper-triangular matrix representation with the correct coordinate conversion. Test direct product additive coordinates.
- AD versus analytic left-trivialized gradients and centered finite differences for representative inputs/parameters; compare on repeated token IDs, minibatches and unused rows. For zero bracket, compare full model and optimizer trajectories against ordinary dense Adam, including moments and update counters. Verify exactly one embedding update per successful batch, and independent optimizer states across seeds.
- Check that all group states remain finite and shape-valid, and all logits/gradients are finite. Test ordered fusion and reversal behavior, oracle and split/label coverage, deterministic data order and exact resumed trajectory including optimizer moments. Check eager vs any CUDA graph/multi-stream path at realistic steps before adopting it.
- Verify no test labels are opened in fitting or pilot. Assert all planned group/seed/task combinations and actual parameter counts. Record tolerances, observed errors, software/hardware, and any changes before freeze. Do not suppress genuine instabilities or silently clip.

## B8. Evaluation and interpretation

Primary loss is mean per-component terminal test cross-entropy. Secondary: joint and component accuracies, min-validation checkpoint test metrics, absolute train fit, per-class margins, reversal accuracy and runtime/compute. Estimate paired gain over the matching Euclidean baseline for H3 at d3 and H3×R², H5 at d5, each on both tasks: six primary contrasts. Use simultaneous two-sided 95% Bonferroni paired t intervals across all six; practical gain threshold 0.05 nats per component. Report pointwise intervals and all seed differences. Interpret negative, inconclusive and practical gain classifications according to PHASE2.md. The baseline failure gate uses validation only; report triggered diagnostics separately.

Mechanistic diagnostics at every saved milestone:

- Coordinate distributions and norms of embeddings/activations, group bracket terms and Jacobian singular values on fixed train/val probe pairs. Decompose each residual update into additive and bilinear central terms; record relative magnitudes without imposing a regularizer.
- Compare gradients and update norms in storage coordinates and left-trivialized basis. Track any central-coordinate amplification, saturation and nonfinite states. Report per-parameter and per-group Adam norms where meaningful.
- Examine whether learned embeddings reconstruct target group relations. Fit affine/procrustes probes to true coordinates on training-only token subsets, assess held-out tokens; allow for automorphisms, scale and basis ambiguity. Report pair-product latent class concentration/separation; for finite class probes, train readout on train split only, assess on held-out pairs. A good linear probe or alignment is not proof of an implemented group homomorphism.
- As a post-hoc diagnostic, evaluate fixed weights with bilinear group terms removed, without changing their shape or decoder; assess how much predictions change. This intervention does not isolate a training causal effect; report it alongside the actual model.

A useful result should improve on a credible baseline and not only on a group-matched task. A loss advantage with low absolute accuracy is a diagnostic signal, not an automatic success. If only B-nc benefits, report task alignment rather than universality. If the groups have no reliable advantage, this is negative/inconclusive evidence for the specific LGLRH realization. No new groups or optimizer changes without approval.

## B9. Required deliverables and execution order

Create a separate package, CLI, unit tests, frozen config, run plan/manifest, checkpoint index, raw logs, per-run endpoint CSV, paired intervals, figures and `REPORT-PHASE2-B.md` plus a concise scientific note. Preserve Phase I modules and CLI. Include plots of both tasks and dimensions, all seed values, terminal and best-validation, learning curves vs updates and compute, group-product/gradient diagnostics and parameter/runtime costs. Document model format and exact commands. Follow the checkpoint requirements in PHASE2.md including durable storage and full Adam states.

Execute: (i) read source and implement exact group arithmetic and intrinsic optimizer; (ii) verify against ordinary Adam and oracle; (iii) generate and freeze data, hardware pilot and protocol; (iv) run the 120 main trajectories; (v) bounded validation-based diagnostic only if its gate is triggered; (vi) complete held-out evaluation, audit and report; (vii) stop and await the owner. Do not start a transformer, arbitrary Lie group sweep, metric learning, ES or Branch C in this task.
