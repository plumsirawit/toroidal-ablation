# Phase I Attempt 3

The fixed-degree and stochastic implementations passed the mathematical,
CUDA and recovery tests. The [frozen protocol](PHASE1_ATTEMPT3.md)
schedules 256 distinct models for 30,000 updates. The
[run plan](results/attempt3/plan.json) and [manifest](results/attempt3/manifest.json)
record the resolved configuration, software and hardware. See the
[implementation record](notes/attempt3/IMPLEMENTATION.md) for device evidence,
quotient invariance, conditional enumeration and checkpoint policy.

The main sweep is running on `willbanks` and writes to durable storage at
`/var/tmp/toroidal-ablation-attempt3-spongn`. The controller follows the
frozen run plan, waits for all runs to resolve before evaluating held-out
endpoints, and then publishes the audited results here.
