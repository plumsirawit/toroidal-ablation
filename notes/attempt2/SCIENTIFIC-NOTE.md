# Phase I Attempt 2 scientific note

1,040 runs evaluated across the documented grid with the unchanged architecture, zero-decay Adam and fixed updates. This is exploratory reuse of the original split and seeds.

The evaluated results did not establish a practical gain with the planned interval rule.

12 evaluated contrasts had simultaneous intervals entirely below zero.

| Task | d | Euclidean loss | Best periodic k | Periodic loss | Gain | Simultaneous 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| integer | 1 | 3.576 | 1 | 4.386 | -0.810 | [-2.346, 0.725] |
| integer | 2 | 2.072 | 1 | 2.349 | -0.278 | [-2.510, 1.955] |
| integer | 3 | 1.609 | 1 | 1.129 | 0.480 | [-0.991, 1.951] |
| integer | 5 | 0.436 | 4 | 0.502 | -0.066 | [-2.131, 1.998] |
| integer | 32 | 7.769 | 8 | 0.942 | 6.827 | [-6.121, 19.775] |
| integer | 100 | 4.361 | 3 | 1.692 | 2.669 | [-4.711, 10.050] |
| modular | 1 | 3.546 | 1 | 3.785 | -0.238 | [-1.739, 1.262] |
| modular | 2 | 3.327 | 1 | 2.880 | 0.447 | [-3.842, 4.735] |
| modular | 3 | 2.415 | 1 | 3.045 | -0.630 | [-8.600, 7.340] |
| modular | 5 | 3.958 | 1 | 3.083 | 0.874 | [-7.147, 8.896] |
| modular | 32 | 1.406 | 2 | 0.841 | 0.564 | [-5.091, 6.219] |
| modular | 100 | 0.303 | 3 | 0.318 | -0.015 | [-0.689, 0.659] |
