# Phase I Attempt 3 scientific note

256 of 256 runs were trained, evaluated and audited, with 0 recorded failures. All completed runs had 30,000 updates. The checkpoint index contains 2,486 model/optimizer packets and the paired table contains 464 measured seed differences.

A degree-one circle processor can learn a finite approximation to a higher
harmonic. Realizing it as a circle map over the full domain requires a different
degree. We compared 14 independently trained integer triples and a stochastic
selector with the original Euclidean and degree-one models, all at intrinsic
dimension one. The selector trained a shared backbone using integer draws.
Its validation and test predictions used the saved modal triple.

| Baseline | Meaningful gain | Harm | Gain excluded above 0.05 | Inconclusive | Insufficient |
|---|---:|---:|---:|---:|---:|
| E00 | 0 | 1 | 0 | 29 | 0 |
| F06 | 0 | 1 | 1 | 26 | 0 |

No comparison against the Euclidean baseline established a practical gain.

No comparison against the degree-one toroidal control established a practical gain.

The following comparisons had simultaneous intervals entirely below zero.

- Ordinary addition, S00 versus E00, gain -1.558 nats [-2.871, -0.245].
- Ordinary addition, S00 versus F06, gain -0.747 nats [-0.974, -0.521].

For ordinary addition, F10 versus F06 had a simultaneous upper limit of 0.044 nats, below the 0.05-nat practical threshold.


- **Modular addition.** The six degree-four placements ranged from 3.507 nats (F10) to 4.083 nats (F11). E00 averaged 3.546, F06 averaged 3.785, and S00 averaged 4.601 nats. Validation selected initialization in 8 of 8 S00 runs.
- **Ordinary addition.** The six degree-four placements ranged from 4.026 nats (F13) to 4.897 nats (F10). E00 averaged 3.576, F06 averaged 4.386, and S00 averaged 5.133 nats. Validation selected initialization in 0 of 8 S00 runs.

0 of 256 runs reached 50% terminal test accuracy. The highest terminal accuracy was 25.0%.

| Task | Baseline | Pairs | Mean gain (nats) | Simultaneous 95% interval | Outcome |
|---|---|---:|---:|---:|---|
| modular | E00 | 8/8 | -1.054 | [-2.449, 0.340] | inconclusive |
| modular | F06 | 8/8 | -0.816 | [-1.923, 0.291] | inconclusive |
| integer | E00 | 8/8 | -1.558 | [-2.871, -0.245] | harm |
| integer | F06 | 8/8 | -0.747 | [-0.974, -0.521] | harm |

Positive gain is a reduction in terminal test cross-entropy. The inference
uses paired Student intervals adjusted over all 58 planned contrasts. A
gain must exceed 0.05 nats at the lower simultaneous limit to clear the
practical threshold. The comparison against E00 bears on MTLRH. F06 isolates
a comparison within the toroidal architecture family.

At the terminal checkpoint, 102 of 112 modular fixed-circle models and 0 of 8 modular S00 models had a shared-harmonic row-shuffle max-test p-value at most 0.05. This per-checkpoint calibration spans the 16 harmonics and 96 nonzero frequencies, and the across-run count is exploratory. The indexed arrays retain both embedding spectra, phase offsets and branch residuals. The selected terminal modular probes had median angular errors from 0.0062 to 0.2591 turns.

Scalar phase prototypes and ideal characters were fitted with training examples. Validation errors are evaluated as wrapped distances. The half-residue spacing applies to nearest ideal-phase decoding. Dense derivative maps use FP64 evaluation of the archived FP32 weights, with the ReLU derivative away from kinks and PyTorch's selected subgradient at a kink. 514 of 514 dense circle probes met the FP64 lift-error tolerance of 1e-7. Winding from ordered lookup samples depends on the interpolation. Branch assignments are stored at checkpoints. The gaps between checkpoints leave the timing and number of phase slips unidentified.

The run grid was motivated by earlier results from the same split and
seeds. This reuse makes the work exploratory. The stochastic models share
weights across integer triples and use extra forward evaluations. The
experiment holds updates and batch exposure fixed. The separate archived
embedding probes isolate settings for testing the downstream maps and
decoders of one representation. The [full report](../../REPORT-ATTEMPT3.md)
contains all arm-level endpoints and the archive probe outcomes.

The next scientific priority is to understand scalar-model fit, class-wise phase error and decoder capacity before a fresh confirmation or higher-dimensional sweep.
