# Experiment: Mixed Toroidal Latent Representation Hypothesis (MTLRH)

## 1. Objective

Implement and conduct a controlled ablation study of the Mixed Toroidal Latent Representation Hypothesis, as formulated in the accompanying research note.

The objective is to determine empirically whether allocating some of a neural network's fixed intrinsic latent dimension to toroidal coordinates improves learning performance.

This is a scientific investigation, not an optimization competition. Positive, negative and inconclusive results are equally acceptable. Do not selectively report favorable outcomes.

## 2. Scope

Investigate only the original MTLRH.

- Use mixed Euclidean–toroidal latent representations.
- Keep the original task-specific loss function.
- Use standard PyTorch automatic differentiation and optimization.
- Do not investigate general Lie groups, alternative metrics, auxiliary geometric losses or alternative periodic architectures.
- Do not introduce unrelated architectural innovations.

Read the accompanying research note before implementing anything.

## 3. Mathematical requirements

For total intrinsic latent dimension d and toroidal dimension k, use

\[
X_{d,k}=\mathbb R^{d-k}\times(\mathbb R/\mathbb Z)^k.
\]

Represent latent states numerically using coordinates on the universal cover.

Use the periodic feature map

\[
\phi(t)=\frac{1}{2\pi}
(\cos(2\pi t),\sin(2\pi t)).
\]

Use the quotient-compatible feature representation

\[
\Psi_k(u,v)=(u,\phi(v_1),\ldots,\phi(v_k)).
\]

Implement trainable residual processing blocks of the form

\[
\widetilde P_{\theta,k}(z)
=z+G_{\theta,k}(\Psi_k(z)).
\]

The decoder must also respect the quotient structure.

When k = 0, the architecture should reduce to an ordinary Euclidean residual neural network.

Do not apply arbitrary real-valued affine transformations directly to periodic coordinates unless the resulting operation is well-defined on the quotient.

## 4. Implementation requirements

Use Python and PyTorch with the standard CUDA backend when available.

Implement a single configurable architecture family rather than independent implementations for each value of k.

Expose the following configuration parameters:

- Intrinsic latent dimension
- Toroidal dimension
- Network depth
- Hidden layer width
- Learning rate
- Batch size
- Training budget
- Random seed
- Dataset and task

Before conducting experiments, implement automated tests verifying:

- Forward-pass invariance under integer translations of periodic coordinates.
- Gradient invariance under the same translations.
- Quotient compatibility of individual residual blocks.
- Correct behavior for k = 0 and k = d.
- Absence of NaN or infinite gradients.
- Reproducibility of dataset splits and training runs.

## 5. Initial experimental tasks

Investigate two tasks initially.

### Task A: Modular addition

Given two integers a and b in {0, ..., 96}, predict

\[
(a+b)\bmod 97.
\]

### Task B: Ordinary integer addition

Given two integers a and b in {0, ..., 96}, predict

\[
a+b.
\]

Use categorical cross-entropy for both tasks.

Use identical input domains, comparable tokenization and paired dataset splits across the two tasks. Ensure that every output class occurs in the training set.

Create fixed training, validation and test splits. Prevent test-set information from influencing training or model selection.

## 6. Ablation protocol

Initially fix d = 32.

Investigate

\[
k\in\{0,4,8,16,24,32\}.
\]

Use at least five random seeds per configuration, resulting in 60 training runs across the two tasks.

Maintain comparable:

- Trainable parameter counts.
- Network depth.
- Training data.
- Optimizer and learning-rate selection protocol.
- Initialization and feature scales.
- Training compute and hyperparameter tuning budgets.

The sinusoidal feature expansion increases the ambient feature dimension from d to d + k. Account explicitly for this when matching parameter counts and computational costs.

If necessary, adjust hidden widths using a predetermined parameter-matching rule, rather than choosing widths based on experimental performance.

Record exact parameter counts and estimated FLOPs. Do not describe configurations as computationally equivalent if they are not.

Use preliminary smoke tests to establish an appropriate training budget. Freeze the experimental protocol before conducting the main sweep.

If computational resources permit, subsequently extend the sweep to every integer k between 0 and d.

## 7. Evaluation

Record the following for every run:

- Training cross-entropy
- Validation cross-entropy
- Test cross-entropy
- Training, validation and test accuracy
- Gradient norms
- Optimizer steps
- Estimated training FLOPs
- Wall-clock training time
- Peak accelerator memory consumption
- Trainable parameter count

The primary outcome is held-out cross-entropy under a fixed training compute budget.

Accuracy and convergence speed are secondary outcomes.

Compare configurations using paired seeds and report uncertainty in the estimated performance differences. Account for selecting the best configuration from multiple comparisons. Do not treat an isolated favorable seed as evidence for the hypothesis.

## 8. Required visualizations

Produce:

1. Final held-out loss versus toroidal proportion k/d, including uncertainty estimates.
2. Final held-out accuracy versus toroidal proportion.
3. Training and validation loss versus optimizer steps.
4. Validation loss versus cumulative training FLOPs.
5. Wall-clock time and parameter count versus toroidal proportion.
6. Performance difference relative to the Euclidean baseline.

Include all configurations and both experimental tasks.

## 9. Deliverables

Produce a reproducible research repository containing:

- README.md
- EXPERIMENT.md
- Python implementation
- Automated tests
- Experiment configuration files
- Training and evaluation scripts
- Raw experimental logs
- Machine-readable results in CSV or JSON
- Publication-quality plots
- REPORT.md summarizing the findings

Document the hardware, software versions, exact commands, random seeds and configuration used for each run.

## 10. Scientific interpretation

Evaluate whether any nonzero toroidal dimension achieves a meaningful improvement over the Euclidean baseline.

Distinguish between:

- Evidence supporting MTLRH.
- Evidence against MTLRH for the specified task and protocol.
- Inconclusive evidence.

A negative result does not falsify MTLRH for all learning problems. A positive result does not establish its validity for general language modelling or mathematical reasoning.

Report all limitations and possible confounding variables.

Do not expand the research scope or alter the hypothesis in response to unfavorable results.

## 11. Execution order

1. Read the accompanying research note.
2. Inspect available hardware and software resources.
3. Design the implementation and document any necessary engineering decisions.
4. Implement the architecture and automated mathematical correctness tests.
5. Conduct smoke tests.
6. Establish and freeze the experimental protocol.
7. Execute the controlled ablation.
8. Analyze the results and prepare the research report.

Proceed autonomously within the available computational budget. Prioritize mathematical correctness, reproducibility and scientific integrity over obtaining positive results.