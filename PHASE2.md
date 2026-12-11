# Phase II — Latent geometry and algebra research program

**MTLRH / LGLRHv1 · Research charter and coordination instructions**  
Author: Sirawit Pongnakintr (project owner) · Draft protocol, 10 December 2026

## 1. Purpose

Investigate whether the intrinsic topology and algebraic structure of latent representations, together with optimization procedures respecting those structures, influence learnability under otherwise comparable neural architectures.

The original Mixed Toroidal Latent Representation Hypothesis (MTLRH) concerns `X(d,k) = R^(d-k) × T^k`, where `T = R/Z`. The Lie Group Latent Representation Hypothesis (LGLRHv1) extends this to effectively representable finite-dimensional Lie groups `G`, with intrinsic updates of directly trainable group-valued parameters. Neither hypothesis predicts that every task benefits, nor that any particular Lie group is universally optimal. Matrix representations are optional; computability and efficiency are distinct requirements.

For a fixed task distribution, model family, dimension, training algorithm and budget, write `R(G)` for expected held-out task loss over training randomness. The empirical question is whether some admissible non-Euclidean group yields `R(G) < R(R^d)` under an explicitly specified comparison. MTLRH is the connected abelian specialization. All quantitative claims must name the task, architecture, optimizer, dimension, numerical realization and budget. A finite study can reject a practical gain in a specified family, not universally disprove an existential statement over all tasks and groups.

## 2. Close Phase I without rewriting its conclusion

The existing evidence is in [Attempt 1](REPORT.md), [the d=5 follow-up](REPORT-d5.md), [Attempt 2](REPORT-ATTEMPT2.md), [Attempt 3](REPORT-ATTEMPT3.md), and their corresponding notes, code, result tables and checkpoints. Preserve these as immutable provenance. Check the actual repository before citing paths in a new report.

| Phase I study | Main and diagnostic training runs | Interpretation |
|---|---:|---|
| Attempt 1 | 624 | One supported practical improvement (ordinary addition, d=32, k=8); several unfavorable modular-addition comparisons. |
| Attempt 2 | 1,040 | No established practical improvement under zero-decay Adam and equal updates; 12 of 114 simultaneous intervals supported harm. |
| Attempt 3 | 256 | No established gain among the 58 planned contrasts; categorical degree search was unfavorable, and all scalar models remained below 50% terminal test accuracy. |

The 1,920 total excludes smoke tests and separate interventions. Attempt 2 and 3 reused the original split and seeds. Attempts 1 and 2 differ in both optimizer and stopping rule; do not attribute their difference to weight decay alone.

Phase I is finished for the existing residual-MLP arithmetic benchmark. It is predominantly negative evidence for the tested model families, not a universal rejection of MTLRH. Mechanistic work identified high-harmonic representations, imperfect learned phase separation and degree-one processor restrictions. In Attempt 3, 102/112 modular fixed-circle models passed the within-checkpoint shared-harmonic permutation diagnostic, versus 0/8 categorical models. This is an exploratory count, not a multiple-run confirmatory test. The frozen seed-253 intervention favored a multiharmonic readout on mean loss, but was not parameter-matched. The specific causal contribution of homotopy restrictions and shared-weight interference remains unproven.

A scalar lookup table on a discrete input set has no intrinsic winding number until an interpolation is chosen. Also, a character `a ↦ [ra/p]` with `r` nonzero modulo prime `p` is faithful even if `r ≠ ±1`. Do not confuse inferred winding, character coherence, precision, class separation and successful computation. A continuous processor of the form `g exp(H(g))` is homotopic to the identity; that theorem is independent of the empirical failure mechanisms.

## 3. Branches and order of execution

| Branch | Question | Status and authority |
|---|---|---|
| B — Contractible Lie groups | Does changing group multiplication and intrinsic optimizer dynamics improve learning when the underlying manifold is still R^d? | First priority. Read [PHASE2_BRANCH_B.md](PHASE2_BRANCH_B.md). |
| A — Toroidal transformers | Does mixed periodic geometry help on broader periodic sequence tasks in a transformer architecture? | Second priority; independent of B. Read [PHASE2_BRANCH_A.md](PHASE2_BRANCH_A.md). |
| C — Topological optimization | How can we learn across homotopy sectors or overcome phase-slip barriers? | Deferred. Read [PHASE2_BRANCH_C.md](PHASE2_BRANCH_C.md); do not launch training without explicit authorization. |
| D — Lie group latent diffusion | Does the geometry of the stochastic transport in a learned latent diffusion model change generative quality against a dimension-matched Euclidean baseline? | Added 11 December 2026 by [PHASE2_BRANCH_D.md](PHASE2_BRANCH_D.md); D0 and D1 authorized, D2 and D3 require owner approval. Cross-reference only; the A–C rows and Phase I conclusions above are unchanged. |

These are parallel scientific questions, not a sequence of modifications aimed at making a chosen hypothesis win. B deliberately starts with simply connected **contractible** nilpotent groups (not merely simply connected groups such as SU(2)). A tests the periodic hypothesis on a different architecture and more suitable tasks. C investigates limitations and alternatives without becoming a prerequisite for B or A. Eventually A and B may converge in one architecture and benchmark family, but only after each branch has an interpretable standalone result.

**Codex authority:** the branch file determines the implementation scope. This charter governs common controls, reporting and stopping. Starting one branch is not permission to run another. Do not implement all branches at once. Do not add tasks, search spaces, training budgets or mechanisms in response to poor test results. Obtain project-owner approval before starting a proposed extension. No cloud spending, reservations, remote transfers, or changes to prior artifacts without authorization. Use only a compute host and reservation actually authorized by its administrator; inspect the environment and respect resource policies.

## 4. Shared experimental principles

### 4.1 What a fair comparison means

- Fix the intrinsic dimension within each contrast. Distinguish it from ambient storage dimension, feature width, head width and parameter count. Include an additive Euclidean baseline in every relevant dimension and task. Use the same architecture skeleton, input/output information, data, update budget, initialization policy (with metric/feature scaling documented), learning-rate selection and evaluation protocol.
- A structure-matched baseline fixes widths/depth; a parameter-matched baseline targets comparable numbers of trainable scalars, with a stated deterministic adjustment rule. Neither alone isolates geometry. Report both when the branch calls for it. Where group operations change computation, describe the result as the effect of the architecture and training protocol together.
- Compare equal optimizer updates and batch size as the primary exposure control; measure FLOPs, wall time, memory, throughput and actual examples. Do not claim equal compute when operations differ. Use measured inference costs and analytical training-cost breakdowns; count transcendental operations separately or explain the proxy. Multihead/feature expansion and discrete search costs must be charged.
- Use categorical tokens with no task-specific numerical embeddings in primary discovery experiments. Geometrically informed input experiments and hand-set algebraic constructions are valid *diagnostics*, not evidence for spontaneous representation discovery. Ensure Euclidean controls can use input order wherever the target is order-sensitive.
- A poor Euclidean baseline is a warning about the benchmark. Explicitly report absolute fit, chance accuracy, oracle checks and saturation; do not claim a useful learning advantage solely from two failed models. Do not claim failure of geometry simply because one architecture underfits. Keep a small predeclared capacity/learning-duration sensitivity study if specified, rather than continually tuning until a win.

### 4.2 Data, randomization and test isolation

Use fresh split seeds and training seeds in Phase II. Historical Phase I seeds/split may be used only for labeled regressions or mechanistic interventions. Freeze dataset-generation code, actual examples or reproducible hashes, vocabularies, split sizes and label coverage before main training. Pair splits and minibatch streams across compared arms where shape permits. Separate initialization, sampler, dropout (if used), and geometry-specific RNG streams. Partition equivalence-related examples (e.g. permuted sums) together when the benchmark claims out-of-combination generalization. Prevent held-out examples and labels from affecting training, tuning, stopping or architecture selection. Record any unavoidable exceptions. Pilot uses train/validation only. No test evaluation until the intended cohort is complete or a predeclared tranche closes.

### 4.3 Training and checkpoint semantics

Ordinary trainable real-valued weights use ordinary autodiff and the branch's optimizer. Directly trainable group-valued states use intrinsic update semantics; a coordinate representation is not itself a Euclidean optimization parameter. Activations are recomputed each forward pass, not independently updated by the optimizer. For toroidal lifted embeddings, zero-decay Adam is lattice-translation compatible in exact arithmetic. In nonabelian groups, use the specified left-trivialized optimizer and basis, not an unannounced additive update to group coordinates. No Euclidean weight decay on quotient parameters. Keep real weights zero-decay unless a separate matched regularization study is authorized.

Preserve initialization, fixed intermediate checkpoints, final model and earliest minimum-validation-loss model. Each packet must contain the full weights, all optimizer states and counters, random/sampler state or deterministic immutable replay specification with cursor, branch configuration, model format version, source revision/hash, split hash, step, diagnostics and validation selection. Check exact continuation on the reference backend. If exact numerical replay is unavailable on another backend, state the tolerance and distinguish warm starts from continuation. Write atomically, index and hash files; do not commit bulky tensors to GitHub. Archive to durable authorized storage, not only `/tmp` or an ephemeral reservation. Every report must specify how the author retrieves the complete artifacts. Do not delete prior checkpoints or repair missing optimizer states by inventing moments.

## 5. Shared evaluation and reporting

1. Primary endpoint is terminal held-out task cross-entropy after a fixed update count, unless a branch explicitly defines another loss. Validation-selected checkpoint is secondary, with identical logging/selection schedule for all arms. Record task-appropriate accuracy (including exact joint accuracy for vector outputs), margins, training fit, per-seed values, stability, learning curves versus updates and FLOPs, and resource costs. Compare corresponding within-seed risks with `gain = loss(baseline) - loss(arm)`.
2. Predeclare the finite contrast family and a practical gain threshold. Use paired estimates and simultaneous intervals (Bonferroni Student intervals, or a specified equivalent). Report pointwise intervals separately. State that inference is conditional on the split, approximate at small seed count, and not proof of universal superiority. Sign-test sensitivity with multiplicity adjustment is optional; report its limited power. Do not declare equivalence merely from failure to reject. Include failed or incomplete runs and define the estimand if exclusions are necessary.
3. Select models using validation only. Terminal test comparisons in a search grid are exploratory when ranked after testing. Reserve fresh splits and seeds for independent replication of nominated contrasts; never reuse the final test to choose a winner. If repeated tests inform design, label results exploratory.
4. Record mechanistic diagnostics without changing the loss. Include successful and unsuccessful trajectories; do not interpret a degree/coherence/Jacobian score as proof of a learned algorithm. Use explicit intervention controls and note any task labels or oracle information used by probes.
5. Include a plain-language scientific note, a complete technical report, reproducible CLI, tests, manifest, resolved configs, run status, raw learning curves, per-run metrics, paired contrasts, figures, checkpoint index and access instructions. Keep compact exports in `results/phase2/<branch>/` and notes in `notes/phase2/<branch>/`; code under `toroidal/phase2/<branch>/` (or a documented separate package). Keep Phase I commands working. Report every material deviation and its reason; do not silently replace the protocol.

## 6. Decision gates and finite stopping policy

- **Gate 0:** implement and test mathematical correctness, establish oracle representability or a suitable diagnostic, and smoke-test resource requirements before freezing the study. Correct implementation bugs before main results are examined, recording them. Stop and report if the model cannot pass the invariance/update/reproduction checks; do not fill results with invalid runs.
- **Gate 1:** run only the prespecified initial cohort. If its baseline and variants are effectively chance or have very poor train fit, do the predeclared capacity/horizon diagnostic (if any) and label the benchmark uninformative if it remains so. Do not extrapolate such results to LGLRH generally.
- **Gate 2:** a promising primary contrast warrants at most one fresh replication cohort of comparable scope before additional architecture development. A new task or algorithm requires a separate protocol. For C, the activation gate in its branch file must also be satisfied.
- **Gate 3:** if the planned A/B cohorts and their bounded diagnostics fail to yield a reproducible useful advantage on adequately solved baselines, close this initial Phase II program. If intervals are wide, write inconclusive rather than claiming that a gain was excluded; the program may still be discontinued on resource grounds. A supported gain is a reason to replicate and examine efficiency, not a reason to claim universality. Proceed to another research direction if warranted.

The branch grids, capacities, seed counts, practical thresholds and budgets are proposed engineering choices, not established optima. A branch may be revised by the owner *before* its freeze; preserve the original and revision history. No autonomous expansion beyond the approved runs. The goal is an honest empirical account of where latent group structure helps, hurts, or changes nothing.
