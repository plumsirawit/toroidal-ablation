# Frozen analysis and training protocol

The conclusions apply to the model and training setup described here. The
initial grid is confirmatory. The remaining integer values of k are a
prespecified exploratory extension. The extension uses the same initialization
and sampling seeds, splits, optimization settings, and compute cap.

## Data and model

Split the 4,753 unordered operand groups at approximately 65% / 17.5% / 17.5%.
Reserve one randomly chosen group for each ordinary sum in training, then
shuffle the remaining groups with seed 61297. Include both orders of each group
in its assigned split. This shares the input split across tasks, ensures
training class coverage for both label spaces, and prevents reversed-pair
leakage. Cross-entropy is averaged over ordered pairs, and inference is
conditional on this split.

Sum two position-specific embeddings into one 32-dimensional lifted state.
Use three residual MLP blocks with ReLU and a linear decoder on the invariant
features. Each initial real coordinate has expected squared norm equal to the
squared norm of a sine–cosine pair. Scale first-layer initialization by the
intrinsic fan-in, and scale the residual output initialization by hidden width
and depth. Match parameter counts separately within each task by choosing the
nearest integer hidden width to the analytic parameter-matching solution,
anchored at width 128 for the Euclidean model. Verify actual counts directly
from trainable tensors. Parameter matching across tasks is affected by the
number of output classes.

## Budget and smoke runs

The six smoke runs use seed 1024 and k equal to 0, 16, or 32 on both tasks.
They access training and validation metrics. They were run with batch size 256,
constant AdamW learning rate 0.003, weight decay 0.01, and a cap of 200 billion
estimated training FLOPs. These runs completed in approximately 16–29 seconds
each on the shared CPU with six workers. They showed learning within the
budget, along with divergence between validation loss and accuracy on some
curves. The main study retains the smoke budget and optimization settings for
all configurations, to measure behavior at a common finite cost across both
learning and potential overfitting regimes. The terminal checkpoint is the
primary endpoint. A validation minimum from the curves may contextualize
convergence and overfitting.

Use a fixed batch size and sample shuffled full batches without replacement
within each permutation, discarding its final incomplete batch. Model and
sampler use independent deterministic streams. Train each run for the floor of
the common budget divided by its estimated FLOPs per step. The estimates count
multiply-add as two operations. They include dense forward and backward work,
bias accumulation, residual additions, ReLU, embeddings, an approximate
cross-entropy charge, and a per-parameter AdamW charge. The periodic forward
and backward pass is charged 12 scalar operations per coordinate and use of the
feature map, treating a transcendental as one nominal operation. These are
analytical estimates. They exclude validation and test evaluation, data handling,
memory traffic, and hardware-specific costs of trigonometric operations.
Report runtime and parameter counts separately and treat wall time as
descriptive on the shared host.

Train all runs for a sweep before computing its test metrics. Use the same
eight seeds for all configurations and both tasks, as recorded in the JSON
configs. The exploratory grid fills the remaining 27 values of k. Protocol
choices use smoke data and resource availability.

## Outcomes and inference

The primary contrast is the difference in end-of-budget test cross-entropy
in nats, defined as the Euclidean baseline minus each nonzero k for the same
task and seed. Positive values favor the toroidal configuration. Set the
practical threshold to 0.05 nats per example, equivalent to roughly 5% higher
geometric mean assigned probability to the correct answer. Estimate the mean
paired differences with two-sided Bonferroni simultaneous 95% confidence
intervals across all ten primary comparisons, using Student's t for seed-level
differences. Also report one-sided Holm-adjusted paired t p-values against the
0.05-nat threshold. The intervals determine the interpretation. A lower bound
above the threshold supports a meaningful improvement. If all upper bounds
for a task fall below the threshold, the sweep provides evidence against a
meaningful gain on the sampled grid, even if some smaller gains remain
possible. A bound spanning the threshold is inconclusive for that comparison.
The seed model assumes approximately normal paired differences. Report an
exact sign-test sensitivity analysis for the median, separately Holm adjusted.
Uncertainty here is over initialization and sample ordering at fixed data split.

Report the extension descriptively using pointwise 95% seed intervals.
Use validation curves, endpoint accuracy, resource measurements, and test
performance for every configuration in the descriptive analysis. Report
descriptive test rankings with the caveat that winners chosen from many
configurations can have inflated observed gains.

## Five-dimensional follow-up

The follow-up uses intrinsic dimension 5 and sweeps all six values of k from
0 through 5. Its configuration differs from the primary 32-dimensional
configuration only in intrinsic dimension and the sweep grid. It uses the
same data split, eight paired seeds, initialization rules, model family,
three blocks, baseline width, optimizer schedule, and estimated training
FLOP cap. The smaller models can take more optimizer steps within that cap.

Use the same primary endpoint and practical threshold. Treat the five
nonzero comparisons per task as a new family of ten for simultaneous 95%
intervals and Holm-adjusted sensitivity tests. Compare each setting to the
five-dimensional Euclidean baseline. Comparisons with the 32-dimensional
study are descriptive.
