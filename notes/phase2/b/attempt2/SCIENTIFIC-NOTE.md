# Phase II Branch B Attempt 2 scientific note

The mean B-nc B11 gain over B00 was 0.0091 nats per component across 48 of 48 paired panels. The paired Student 95% interval was [-0.0375, 0.0557] and the paired bootstrap sensitivity interval was [-0.0352, 0.0539]. The zero-threshold result was **inconclusive**. The 0.05-nat practical gain was **inconclusive**.

The replication leaves the practical gain uncertain. The effect estimate and its interval are the basis for this conclusion.

The original Branch B point estimate was +0.0589 nats per component on its single shared split. The fresh-panel estimate was 0.0091. This comparison of point estimates is descriptive. The B-nc algebra and optimizer main effects were -0.0082 and 0.0173, with simultaneous intervals [-0.0782, 0.0618] and [-0.0159, 0.0506]. The interaction estimate was -0.0030 with interval [-0.0665, 0.0605].

The B-nc optimizer-only arm reached 86.68% mean joint accuracy, and the reference reached 84.17%. This accuracy comparison is descriptive. The full B-sym gain was -0.0136, with simultaneous interval [-0.0287, 0.0016]. The full B-add interval was [-0.0051, 0.0038], and its reference reached 99.92% joint accuracy.

In B-nc, the full arm used 42.7% more mean training time at the fixed exposure.

The panel design separates the contribution of forward noncommutative
operations from the basis and composition law used by Adam. Both factors
use the same parameter shapes and share initialization within each panel.

| Task | Effect | Family | Panels | Mean | SD | SE | Pointwise 95% | Family interval | Direction | 0.05-nat gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-add | full | secondary | 48 | -0.0006 | 0.0104 | 0.0015 | [-0.0037, 0.0024] | [-0.0051, 0.0038] | inconclusive | excluded |
| B-add | algebra | secondary | 48 | 0.0004 | 0.0089 | 0.0013 | [-0.0022, 0.0030] | [-0.0034, 0.0042] | inconclusive | excluded |
| B-add | optimizer | secondary | 48 | -0.0010 | 0.0077 | 0.0011 | [-0.0033, 0.0012] | [-0.0043, 0.0023] | inconclusive | excluded |
| B-add | interaction | secondary | 48 | 0.0003 | 0.0151 | 0.0022 | [-0.0041, 0.0047] | [-0.0062, 0.0068] | inconclusive | not defined |
| B-add | F_at_O0 | exploratory | 48 | 0.0003 | 0.0062 | 0.0009 | [-0.0015, 0.0021] | [-0.0015, 0.0021] | inconclusive | excluded |
| B-add | F_at_O1 | exploratory | 48 | 0.0006 | 0.0153 | 0.0022 | [-0.0039, 0.0050] | [-0.0039, 0.0050] | inconclusive | excluded |
| B-add | O_at_F0 | exploratory | 48 | -0.0012 | 0.0113 | 0.0016 | [-0.0045, 0.0021] | [-0.0045, 0.0021] | inconclusive | excluded |
| B-add | O_at_F1 | exploratory | 48 | -0.0009 | 0.0101 | 0.0015 | [-0.0038, 0.0020] | [-0.0038, 0.0020] | inconclusive | excluded |
| B-nc | full | primary | 48 | 0.0091 | 0.1604 | 0.0232 | [-0.0375, 0.0557] | [-0.0375, 0.0557] | inconclusive | inconclusive |
| B-nc | algebra | secondary | 48 | -0.0082 | 0.1627 | 0.0235 | [-0.0555, 0.0390] | [-0.0782, 0.0618] | inconclusive | inconclusive |
| B-nc | optimizer | secondary | 48 | 0.0173 | 0.0772 | 0.0111 | [-0.0051, 0.0398] | [-0.0159, 0.0506] | inconclusive | inconclusive |
| B-nc | interaction | secondary | 48 | -0.0030 | 0.1476 | 0.0213 | [-0.0459, 0.0398] | [-0.0665, 0.0605] | inconclusive | not defined |
| B-nc | F_at_O0 | exploratory | 48 | -0.0067 | 0.1791 | 0.0259 | [-0.0587, 0.0453] | [-0.0587, 0.0453] | inconclusive | excluded |
| B-nc | F_at_O1 | exploratory | 48 | -0.0097 | 0.1782 | 0.0257 | [-0.0615, 0.0420] | [-0.0615, 0.0420] | inconclusive | excluded |
| B-nc | O_at_F0 | exploratory | 48 | 0.0189 | 0.1104 | 0.0159 | [-0.0132, 0.0509] | [-0.0132, 0.0509] | inconclusive | inconclusive |
| B-nc | O_at_F1 | exploratory | 48 | 0.0158 | 0.1032 | 0.0149 | [-0.0141, 0.0458] | [-0.0141, 0.0458] | inconclusive | excluded |
| B-sym | full | secondary | 48 | -0.0136 | 0.0353 | 0.0051 | [-0.0238, -0.0033] | [-0.0287, 0.0016] | inconclusive | excluded |
| B-sym | algebra | secondary | 48 | -0.0090 | 0.0573 | 0.0083 | [-0.0256, 0.0077] | [-0.0336, 0.0157] | inconclusive | excluded |
| B-sym | optimizer | secondary | 48 | -0.0046 | 0.0538 | 0.0078 | [-0.0202, 0.0110] | [-0.0277, 0.0186] | inconclusive | excluded |
| B-sym | interaction | secondary | 48 | 0.0141 | 0.1067 | 0.0154 | [-0.0169, 0.0451] | [-0.0318, 0.0600] | inconclusive | not defined |
| B-sym | F_at_O0 | exploratory | 48 | -0.0160 | 0.0761 | 0.0110 | [-0.0381, 0.0060] | [-0.0381, 0.0060] | inconclusive | excluded |
| B-sym | F_at_O1 | exploratory | 48 | -0.0019 | 0.0805 | 0.0116 | [-0.0253, 0.0215] | [-0.0253, 0.0215] | inconclusive | excluded |
| B-sym | O_at_F0 | exploratory | 48 | -0.0116 | 0.0697 | 0.0101 | [-0.0319, 0.0086] | [-0.0319, 0.0086] | inconclusive | excluded |
| B-sym | O_at_F1 | exploratory | 48 | 0.0025 | 0.0814 | 0.0118 | [-0.0212, 0.0261] | [-0.0212, 0.0261] | inconclusive | excluded |

The test results concern new pairs of seen tokens across independently
seeded partitions. The four-arm comparisons and frozen prediction
interventions answer different questions about training and trained-model
dependence. The [full report](../../../../REPORT-PHASE2-B-ATTEMPT2.md)
includes joint and component performance, efficiency and archive details.

Close this training sweep at its prespecified boundary. The archived paired trajectories provide a basis for examining seed-dependent failures and which prediction stages rely on the bracket.
