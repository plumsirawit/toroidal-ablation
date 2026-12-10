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

## Checkpoint retention

The durable checkpoint directory is
`/var/tmp/toroidal-ablation-attempt2-spongn/runs` on `willbanks`. The
[checkpoint amendment](results/attempt2/checkpoint-amendment.json) and
[handoff record](results/attempt2/checkpoint-handoff.json) record the
change in artifact retention while keeping the frozen training protocol.

At the handoff, the verified inventory contained 939 model files for 120
completed runs. Every run had initialization weights, all six milestones
including the terminal checkpoint, and its validation-selected weights.
These runs were preserved without restarting them. The original runner
never saved positive-step Adam moments. The amended runner writes Adam
sidecars and supports exact recovery from its checkpoint pairs.

The cutover index with SHA-256 hashes is
`/var/tmp/toroidal-ablation-attempt2-spongn/checkpoint-index.csv`.
The final report will reference the complete index at
`/var/tmp/toroidal-ablation-attempt2-spongn/analysis/checkpoint-index.csv`.

The first production verification after the handoff checked 128 completed
runs, including eight with complete Adam archives. It also verified the
SHA-256 hashes of all 939 legacy weight files and the completion records
of all 120 legacy runs against the pre-handoff snapshot. The
[verification counts](results/attempt2/checkpoint-handoff-verification.json)
describe this snapshot. The corresponding index is
`/var/tmp/toroidal-ablation-attempt2-spongn/checkpoint-index-current.csv`.
