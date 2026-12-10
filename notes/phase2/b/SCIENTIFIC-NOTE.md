# Phase II Branch B scientific note

120 of 120 main runs reached the terminal endpoint. 0 main runs recorded failures. The archive index contains 1,659 model and optimizer packets.

0 of six contrasts cleared the 0.05-nat practical threshold with the simultaneous intervals. 0 intervals supported harm. 2 additional contrasts excluded a gain of 0.05 nats, and 4 remained inconclusive.

| Task | Candidate | Control | Pairs | Gain | Pointwise 95% | Simultaneous 95% | Outcome |
|---|---|---|---:|---:|---:|---:|---|
| B-add | H3 | R3 | 12/12 | 0.0006 | [-0.1674, 0.1686] | [-0.2442, 0.2455] | inconclusive |
| B-add | H3xR2 | R5 | 12/12 | -0.0007 | [-0.0021, 0.0006] | [-0.0027, 0.0012] | practical gain excluded |
| B-add | H5 | R5 | 12/12 | 0.0001 | [-0.0004, 0.0006] | [-0.0007, 0.0008] | practical gain excluded |
| B-nc | H3 | R3 | 12/12 | -0.0330 | [-0.1007, 0.0346] | [-0.1317, 0.0656] | inconclusive |
| B-nc | H3xR2 | R5 | 12/12 | 0.0589 | [-0.0456, 0.1635] | [-0.0935, 0.2114] | inconclusive |
| B-nc | H5 | R5 | 12/12 | 0.0403 | [-0.0355, 0.1161] | [-0.0702, 0.1508] | inconclusive |

On B-add at d=5, R5 reached 99.97% mean joint accuracy. The additive baseline was near saturation. On B-nc at d=5, mean joint accuracy was 85.93% for R5 and 93.22% for H3xR2 and 91.07% for H5. These accuracy differences are descriptive.

The two tasks use the same token vocabulary and ordered-pair partitions. B-add
uses coordinate addition. B-nc uses the noncommutative rank-one Heisenberg
law in rescaled coordinates. All groups are contractible and are compared
with an additive group of the same dimension. Exact joint accuracies and the
bounded capacity diagnostic contextualize the loss comparisons.

| Task | Width | Group | Seeds | 30k validation joint | 100k train joint | 100k validation joint |
|---|---:|---|---:|---:|---:|---:|
| B-add | 128 | R3 | 4 | 68.79% | 78.69% | 78.21% |
| B-add | 128 | H3 | 4 | 72.65% | 78.84% | 78.58% |
| B-add | 512 | R3 | 4 | 69.58% | 79.24% | 77.77% |
| B-add | 512 | H3 | 4 | 66.99% | 76.93% | 76.59% |
| B-nc | 128 | R3 | 4 | 13.77% | 40.59% | 37.94% |
| B-nc | 128 | H3 | 4 | 12.36% | 22.56% | 20.41% |
| B-nc | 512 | R3 | 4 | 17.07% | 35.79% | 32.67% |
| B-nc | 512 | H3 | 4 | 14.59% | 27.84% | 25.81% |

The study tests one architecture, optimizer, budget and split. The
[full report](../../../REPORT-PHASE2-B.md) includes absolute fit, prediction
reversals, ablations and resource measurements.
