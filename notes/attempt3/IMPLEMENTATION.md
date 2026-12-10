# Attempt 3 implementation and execution

The Attempt 3 code uses the original data constructor, initialization and
backbone parameter shapes. The Euclidean control and fixed degree-one model
match the original deterministic forward and backward computations for
equal weights. In the circle model, a shifted input changes the linear lift
term by the integer product of the degree and shift. The invariant feature
map gives the residual branch identical input. Applying this identity
through three layers multiplies the degrees, and the decoder sees unchanged
features. The tests cover the lift relation for all 729 supported triples,
representative shifted logits and gradients, and an exact isolated
fourth-harmonic arithmetic reference.

The stochastic arm draws a single integer triple from the three marginal
categorical laws per minibatch. The uniform variates are reproduced from a
dedicated CPU Torch generator, with a frozen seed offset and sequence
fingerprint. Inverse-CDF sampling uses FP64 accumulation of the FP32
probabilities. The backbone and both types of Adam updates use FP32.
Conditional enumeration reuses the common prefix and selected
layer's unchanged residual correction. All nine scalar losses are computed
at the old weights and detached. One independent Adam per layer advances
only when selected. During the uniform warm-up the degree optimizers have
empty state. The sampled-weight and degree gradients are both formed
before either can affect the other's objective.

The eager and CUDA graph implementations share the same update function.
For stochastic execution, a graph belongs to a single run and scheduled
layer. Its batch indices, three uniform draws and temperature are mutable
buffers, so replay resamples an integer triple from the current probabilities.
No Python choice of sampled degree is captured. Fixed arms run independent
CUDA graphs and optimizer states on separate streams. The exact simulation
and checkpoint replay tests used the installed FP32 CUDA backend, with
AMP and TF32 disabled. The [correctness log](../../results/attempt3/correctness.log)
records tolerances and maximum errors.

The CUDA pilots used 1,200 and 1,600 updates on `willbanks`. The pilots
covered Euclidean, negative, zero, identity, high-degree, and stochastic
models. Each stochastic smoke run went beyond the 1,000-step warm-up. The
only labels loaded by pilot fitting were train and validation labels. The
[four-stream pilot](../../results/attempt3/pilot-four-streams.json) and
[eight-stream pilot](../../results/attempt3/pilot-eight-streams.json)
record training time, overhead, actual conditional evaluations and shared
GPU allocation. The fixed group size was chosen from throughput and memory.
Search runs execute individually. Runtime and device memory for grouped
fixed runs describe the shared execution group.

The [resolved manifest](../../results/attempt3/manifest.json) and
[run plan](../../results/attempt3/plan.json) were frozen on 10 December
2026 before the main sweep. The `willbanks` user service
`toroidal-attempt3-spongn` runs the phases in order and writes a durable
execution log. The initial training revision is `9ed499d`. Its material
source files, preserved data split, batch orders, execution mode and
software build are checked before resuming or evaluating.

The FLOP proxy retains the Attempt 2 backbone count, including its nominal
Adam update. Conditional work is charged separately for the reused
selected-layer residual correction, nine remaining suffix and decoder
evaluations, and categorical operations. Trigonometric and categorical
costs are nominal. Full evaluation and checkpoint overhead are reported
separately. Equal backbone steps control sample exposure and updates.

Checkpoint packets hold initialization, scheduled milestones, and the
validation-selected snapshot, including weights, backbone Adam, all three
stochastic Adam states, the next batch cursor, the immutable manifest
fingerprint, independent RNG stream IDs and hashes, and the MAP triple.
An interruption can resume from a committed checkpoint pair and its
durable validation history. An attempt with no committed checkpoint restarts
from seed. Earlier attempt directories are preserved. Overlapping roles
share a step-indexed file. Every stochastic logging interval also retains
the integer triples, scheduled layer, sampled cross-entropy, and all nine
conditional losses per selected update in compressed NumPy arrays.

The archive intervention, if the exact Attempt 2 checkpoint and metrics
are accessible, uses its terminal embeddings for all four frozen-encoder
conditions. The intervention schedule is 10,000 zero-decay Adam updates
at 0.003, batch size 256 and seeds 52, 253, and 421. Its checkpoints,
metrics and interpretation are kept outside the 256-run primary study.

The run uses the historical split and paired seeds and remains exploratory.
The interval family across the Euclidean and degree-one controls retains all
58 planned contrasts. No additional dimension or Phase II experiment is
part of this run.

The manifest records the launch and foreground resume commands. Confirm
that the user service is inactive before resuming. The existing frozen
directory is sufficient to identify completed runs and recover interrupted
ones. The machine-readable index lists packet paths relative to that root.
The `runs` directory and the frozen files together preserve the continuation
state. The output `analysis` directory contains the plots, spectral arrays
and measured results.
