# Toroidal latent representation ablation

**Ordinary addition supported the hypothesis under the frozen protocol.**
Using eight periodic coordinates out of 32 reduced mean test cross-entropy
from **9.807 to 4.077 nats**. The paired improvement was **5.730 nats**, with a
simultaneous 95% confidence interval of **[1.131, 10.328]** across the ten
primary comparisons. The interval clears the prespecified threshold of
0.05 nats. Test accuracy increased from 19.7% to 61.7%.

**Modular addition gave no evidence of improvement on the primary grid.**
All five nonzero settings had higher mean test loss than the Euclidean model.
The intervals were entirely unfavorable at `k=16,24,32`. At `k=4,8`, they
included both meaningful improvement and worse performance, so the evidence
for those settings was inconclusive.

## Design

The primary sweep used two tasks, six toroidal dimensions, and eight paired
seeds, for 96 runs. The train, validation, and test splits contained 6,112,
1,649, and 1,648 ordered pairs, respectively. Both orders of each operand pair
were assigned to the same split. Every target class appeared in training.
Both tasks used the same splits and categorical cross-entropy.

The models shared an intrinsic dimension of 32, three residual blocks, and
the same parameter-matching rule. They were trained with AdamW at learning rate
0.003 and batch size 256. Each run used the largest whole number of steps below
200 billion estimated training FLOPs. Smoke runs used training and validation
data to establish the budget before the main sweep. All evaluated checkpoints
were the terminal checkpoints at that budget.

The primary contrasts use the Euclidean baseline minus the toroidal model's
test cross-entropy for each paired seed. Positive values favor toroidal
coordinates. The intervals are two-sided Bonferroni-adjusted 95% Student's
t intervals across all five nonzero dimensions and both tasks. The threshold,
test plan, architecture and budget are recorded in [PROTOCOL.md](PROTOCOL.md).

## Primary results

| Task | Periodic coordinates | Test loss (nats) | Test accuracy | Paired loss gain (nats) | Simultaneous 95% CI |
|---|---:|---:|---:|---:|---:|
| Modular | 0 | 2.181 | 68.5% | — | — |
| Modular | 4 | 6.972 | 43.1% | −4.791 | [−17.348, 7.765] |
| Modular | 8 | 13.213 | 20.5% | −11.032 | [−26.939, 4.875] |
| Modular | 16 | 23.551 | 11.1% | −21.370 | [−37.066, −5.675] |
| Modular | 24 | 31.813 | 0.9% | −29.632 | [−44.836, −14.429] |
| Modular | 32 | 7.402 | 0.8% | −5.221 | [−9.326, −1.117] |
| Ordinary | 0 | 9.807 | 19.7% | — | — |
| Ordinary | 4 | 2.555 | 68.1% | 7.252 | [−0.066, 14.570] |
| Ordinary | 8 | 4.077 | 61.7% | 5.730 | [1.131, 10.328] |
| Ordinary | 16 | 6.499 | 34.0% | 3.308 | [−3.346, 9.962] |
| Ordinary | 24 | 3.491 | 26.6% | 6.315 | [−0.325, 12.957] |
| Ordinary | 32 | 4.078 | 26.0% | 5.728 | [−0.257, 11.713] |

All eight paired seeds cleared the practical threshold for ordinary addition
at `k=8`. The one-sided Holm-adjusted p-value was 0.0080 for the paired t test
and 0.0391 for the exact sign test for the median. Ordinary addition at `k=4`
had the lowest mean test loss and highest mean accuracy on the primary grid.
Its simultaneous interval crossed the practical threshold. The one-sided
p-values and simultaneous intervals use different adjustments. The frozen
decision rule uses the intervals.

## Full-grid extension

The extension added 432 runs at the 27 remaining values of `k`, bringing the
study to 528 runs covering every integer from 0 through 32 on both tasks.
These comparisons are exploratory and use pointwise intervals.

- **Modular addition.** The Euclidean baseline had the lowest mean test loss
  and highest mean test accuracy over all 33 settings. The best nonzero
  setting by mean loss was `k=2`, at 3.159 nats and 57.4% accuracy. Its paired
  gain was −0.978 nats, with a pointwise 95% interval of [−4.495, 2.539].
  The full-grid means were consistently unfavorable, while uncertainty
  leaves room for a benefit at some settings.
- **Ordinary addition.** Every nonzero setting had a lower mean test loss
  than the baseline. The lowest observed mean was 1.244 nats at `k=31`, with
  69.9% accuracy. Its paired gain was 8.563 nats, with a pointwise 95% interval
  of [5.545, 11.580]. The rank and effect estimate are descriptive because
  the setting was selected from the test sweep. The confirmatory result is
  the prespecified comparison at `k=8`.

## Learning curves and interpretation

For ordinary addition, the Euclidean baseline fit the training examples with
100% mean accuracy. Its median lowest logged validation loss occurred at step
400 of 4,112. Across seeds, the mean of those validation minima was 2.895 nats,
and mean terminal validation loss was 9.662 nats. The corresponding validation
minima and terminal loss for `k=8` were 1.435 and 4.042 nats. This shows how
strongly the terminal comparison depends on the training schedule. The
lowest logged checkpoint is a diagnostic drawn from validation curves.

For modular addition, the `k=8,16,32` models also reached 100% mean training
accuracy, while their mean test accuracy ranged from 0.8% to 20.5%. This shows a
generalization gap even in models that fit the training data. Test losses and
accuracies also ranked configurations differently. At `k=32`, modular test
accuracy was near the 1-in-97 chance rate, while mean test loss was lower than
at `k=8,16,24`. Accuracy is insensitive to the probabilities assigned to
incorrect predictions. Cross-entropy penalizes low probability on the correct
answer.

## Compute and reproducibility

The study ran on an AMD EPYC 7763 with PyTorch 2.7.1+cpu and Python 3.12.3 on
Linux. The initial CUDA check ran inside the sandbox, where NVIDIA device
files were hidden, and the sweeps were started on CPU. A later approved
outside-sandbox probe successfully ran a CUDA kernel on the host's NVIDIA RTX
PRO 5000 Blackwell. A separate PyTorch 2.7.1+cu128 smoke check completed all
four combinations of task and endpoint geometry in 162–183 optimizer steps,
with peak PyTorch allocations of 66.3–66.5 MiB. It used training and validation
data only. Both study sweeps used the same CPU backend, one PyTorch thread
per worker, and up to 12 workers. Accelerator memory is recorded as
unavailable for the study runs.

Across the full grid, the largest parameter-count difference from the
within-task baseline was 0.38%, and realized proxy budgets were
199.952–199.999 billion FLOPs. Median training time ranged from 16.1 to
28.8 seconds per configuration on the shared host. These timings exclude
periodic metric evaluation. The FLOP model counts trigonometric functions as
nominal scalar operations, so it cannot capture their hardware cost. The
runtime differences matter even at closely matched estimated FLOPs.

The full ordinary-addition run at `k=8`, seed 52, was repeated on one worker.
Its checkpoint tensors, logged losses, accuracies, and gradient summaries
matched exactly. See [README.md](README.md) for commands and [configs](configs)
for the exact seeds, tasks, optimizer settings and budget.

## Limitations

The result is conditional on one fixed data split, two synthetic tasks, one
architecture family, and a single training budget and optimizer schedule. The
intervals quantify variation across eight seeds at that split. Some paired
loss differences varied widely, making t intervals approximate at this sample
size. The exact sign analysis checks a median contrast under weaker
distributional assumptions. Results could change with a different split,
budget, feature scale, or a validation-selected stopping rule.

The ablation changes periodicity, feature boundedness, input feature width,
and optimization dynamics together. Width adjustments introduce another small
architectural difference. The study measures the combined effect of this
implementation. The conclusions concern these addition tasks and the tested
protocol.

## Results and figures

- [Configuration summaries and intervals](results/summary.csv)
- [Per-run metrics](results/final_metrics.csv)
- [Within-seed differences from baseline](results/paired_differences.csv)
- [Hardware, software, and protocol metadata](results/metadata.json)

The raw JSONL logs and split indices are in
`/tmp/toroidal-ablation-study/{smoke,main,extension,cuda-smoke}` on the run host.
The final checkpoints are in the `main` and `extension` directories.
The six figures are in `/tmp/toroidal-ablation-study/analysis` in vector PDF
and PNG. They cover final test loss, final test accuracy, training and validation
loss against optimizer steps, validation loss against estimated FLOPs, runtime
and parameter count, and paired loss gain. Each figure covers both tasks and
the full grid. Use the analysis command in [README.md](README.md) to regenerate
the figures from the run artifacts.
