# Phase I Attempt 2

The study is in progress. Its frozen plan schedules 1,008 main runs and 32
additional diagnostic runs. The 16 shared diagnostic runs are referenced in
the manifest. Every run is scheduled for 30,000 zero-decay Adam updates.

- [Experimental specification](PHASE1_ATTEMPT2.md)
- [Implementation, hardware evidence and recovery commands](notes/attempt2/IMPLEMENTATION.md)
- [Frozen run manifest](results/attempt2/manifest.json)
- [Machine-readable plan](results/attempt2/plan.json)
- [Correctness transcript](results/attempt2/correctness.log)

The controller prioritizes the predeclared core tranche on `willbanks`.
Raw logs, checkpoints and live progress are under
`/var/tmp/toroidal-ablation-attempt2-spongn`. After training, the controller
will evaluate the terminal and validation-selected checkpoints and generate
the full analysis. At this stage there are no Attempt 2 held-out findings.
