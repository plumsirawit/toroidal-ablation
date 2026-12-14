# First validation tranche

All 64 scheduled trajectories completed 30,000 updates. Shaded bands in the figures show the observed seed range. Every metric below uses validation labels or the training labels used to fit the frequency baseline.

| Task | Uniform joint | Frequency baseline joint | k=0 joint | k=2 joint | Mean paired loss gain |
|---|---:|---:|---:|---:|---:|
| A-mod-1 | 0.2000 | 0.0488 | 0.0290 | 0.1128 | +5.7325 |
| A-mod-2 | 0.0400 | 0.0361 | 0.8902 | 0.0387 | -1.4561 |
| A-mod-3 | 0.0080 | 0.0050 | 0.0072 | 0.0073 | +0.1454 |
| A-add-3 | 0.0002 | 0.0015 | 0.9992 | 0.9699 | -0.0668 |

Reported loss gains are descriptive validation differences in nats per component. The 48 primary contrasts require a separate held-out evaluation of the full study.

Embedding tables report maximum character coherence for harmonics 1–16 and variance-normalized Fourier power for real coordinates. Each geometry uses a maximum statistic over its own coordinates, harmonics and characters under 256 shuffled token assignments, with a plus-one p-value. These are within-table probes. The combined significant rank pools frequencies from the two within-table tests. Coherent embeddings alone do not establish that the model learned the sum algorithm.
