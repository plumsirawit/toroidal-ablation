# Five-dimensional toroidal ablation

**Modular addition favored one periodic coordinate in the means.** At
`k=1`, mean test loss fell from 3.644 to 0.728 nats and accuracy rose from
49.4% to 76.3%. The paired improvement was 2.916 nats, with a simultaneous
95% interval of [−2.769, 8.602]. The contrast remains inconclusive under the
prespecified decision rule.

**Ordinary addition favored the Euclidean baseline in the means.** At
`k=0`, mean test loss was 0.380 nats and test accuracy was 87.3%. All five
periodic settings had higher mean loss. No setting on either task cleared
the prespecified threshold with its simultaneous interval.

## Experimental design

This follow-up fixes the intrinsic latent dimension at 5 and sweeps all six
values of k from 0 through 5. It uses both addition tasks, the original fixed
split, and the same eight paired seeds, for 96 runs. It also retains the
three-block residual architecture, width matching rule, AdamW settings, batch
size, CPU backend, and cap of 200 billion estimated training FLOPs per run.
The [follow-up configuration](configs/d5.json) differs from the
[original configuration](configs/main.json) in the dimension and sweep grid.

The two operand embeddings sum to a five-coordinate state. The residual blocks
and classifier receive 5 + k features because each periodic coordinate is
encoded as a sine–cosine pair. Widths are picked to match parameter counts
within each task, anchored at width 128 for the Euclidean model. The same
estimated FLOP cap permits 23,701–27,533 optimizer steps here, compared with
4,050–4,582 in the primary 32-dimensional sweep.

The endpoint is terminal held-out cross-entropy. A positive paired gain is
the Euclidean baseline loss minus the toroidal model loss on the same seed.
The simultaneous 95% intervals adjust for ten comparisons across both tasks.
The prespecified threshold for a meaningful gain is 0.05 nats per example.
Inference is over seeds on the fixed split. Comparisons with the
[32-dimensional study](REPORT.md) are descriptive. At matched estimated compute,
the latent dimension, parameter count, and number of optimizer updates differ
between the studies. See the [frozen protocol](PROTOCOL.md#five-dimensional-follow-up).

## Results

| Task | k | Width | Parameters | Test loss (nats) | Test accuracy | Paired loss gain (nats) | Simultaneous 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Modular | 0 | 128 | 5,791 | 3.644 | 49.4% | — | — |
| Modular | 1 | 115 | 5,804 | 0.728 | 76.3% | 2.916 | [−2.769, 8.602] |
| Modular | 2 | 103 | 5,778 | 2.408 | 51.9% | 1.236 | [−6.764, 9.237] |
| Modular | 3 | 94 | 5,806 | 5.029 | 12.2% | −1.385 | [−7.459, 4.689] |
| Modular | 4 | 85 | 5,780 | 6.402 | 0.9% | −2.757 | [−8.154, 2.640] |
| Modular | 5 | 78 | 5,796 | 5.906 | 1.0% | −2.261 | [−7.548, 3.025] |
| Ordinary | 0 | 128 | 6,367 | 0.380 | 87.3% | — | — |
| Ordinary | 1 | 112 | 6,368 | 0.493 | 84.8% | −0.113 | [−0.618, 0.392] |
| Ordinary | 2 | 98 | 6,351 | 1.541 | 53.0% | −1.161 | [−3.030, 0.708] |
| Ordinary | 3 | 87 | 6,376 | 1.323 | 57.7% | −0.943 | [−2.714, 0.827] |
| Ordinary | 4 | 77 | 6,380 | 0.581 | 83.7% | −0.201 | [−0.773, 0.370] |
| Ordinary | 5 | 68 | 6,372 | 0.982 | 71.6% | −0.602 | [−1.254, 0.049] |

Parameter counts were within 0.26% of each task's Euclidean baseline.
Realized proxy budgets ranged from 199.992 to 200.000 billion FLOPs when
rounded to three decimals. Median measured training time per configuration
ranged from 80.9 to 116.2 seconds with 12 concurrent CPU workers.

## Interpretation

The modular improvement at `k=1` varied sharply across seeds. Four of eight
pairs improved by more than 5 nats, and the other four worsened by at most
1.4 nats. This accounts for the large favorable mean and the wide interval.
At `k=4` and `k=5`, test accuracy was near the 1-in-97 chance rate. The
ordinary-addition intervals all spanned zero. The interval for the fully
periodic ordinary model had an upper limit of 0.0491 nats, just below the
0.05-nat threshold for a practical gain.

The directions of the observed mean rankings changed from the
32-dimensional study. At `d=32`, all periodic modular configurations were
worse on average and every periodic ordinary-addition configuration was
better on average. At `d=5`, two modular configurations improved on average
and every periodic ordinary-addition configuration worsened on average.
These comparisons measure the combined effect of changing dimension under
a shared estimated FLOP cap. The smaller architectures also have fewer
parameters and take more optimizer steps.

## Reproducibility

The audit verified the 96 run configurations, parameter counts, fixed split,
training source and runtime, estimated compute budget, finite gradient
summaries, and paired intervals. The [reproduction commands](README.md) use
the original implementation and training environment.

- [Configuration summaries](results/d5/summary.csv)
- [Per-run metrics](results/d5/final_metrics.csv)
- [Paired seed differences](results/d5/paired_differences.csv)
- [Run and environment metadata](results/d5/metadata.json)

Raw logs and checkpoints are in `/tmp/toroidal-ablation-study/d5`. The
six figures are in `/tmp/toroidal-ablation-study/analysis-d5` as PDF and PNG.
