# Phase I Attempt 3

The fixed-degree and stochastic implementations passed the mathematical,
CUDA and recovery tests. The [frozen protocol](PHASE1_ATTEMPT3.md)
schedules 256 distinct models for 30,000 updates. See the
[implementation record](notes/attempt3/IMPLEMENTATION.md) for device evidence,
quotient invariance, conditional enumeration and checkpoint policy.

The training controller uses durable storage at
`/var/tmp/toroidal-ablation-attempt3-spongn` on `willbanks`.
There are no held-out Attempt 3 results at this stage.
