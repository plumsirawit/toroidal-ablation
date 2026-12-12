# Phase II Branch A status on Euler

Phase 2A tests whether periodic token coordinates help a transformer fit categorical modular sequence accumulation at fixed intrinsic dimension and approximately matched parameter count. The first tranche covers all four tasks, d=16, k in {0, 2}, and all eight protocol seeds. It uses 64 of the 448 planned trajectories, with eight CPUs and 32 GB RAM on Euler. Test evaluation, the remaining 384 runs, and confirmatory intervals are held at the approval gate.

As of 12 December 2026, the corrected Gate 0 passed. The first validation submission failed before training. The corrected tranche has been released by Slurm and there are 0 of 64 completed validation runs at this snapshot.

## Validation launch failure and recovery

Gate 0 job `24392254` completed. Validation job `24392256` failed while the worker pool was starting because Python's spawn context could not unpickle the training function from the package's `__main__` module. No worker entered training and no checkpoints were produced. Slurm cancelled dependent summary job `24392260`.

The worker entry point now lives in the importable training module. Gate 0 includes a two-update smoke run using the same worker pool as the CLI and verifies the two resulting checkpoints in an isolated directory. The protocol, model, split, and run grid are unchanged. The original manifest, CPU pilot, empty run inventory, and failure log are preserved. [First validation attempt](results/phase2/a/attempt-24392256).

| Recovery stage | Slurm job | Start condition |
|---|---:|---|
| Gate 0 and spawned-worker smoke test | 24610968 | Euler scheduler |
| 64-run validation tranche | 24610976 | Gate 0 succeeds |
| Validation report and diagnostics | 24610977 | All 64 trajectories finish |

The recovered gate passed all seven checks and the spawned-worker smoke run wrote both expected checkpoints. The repeat pilot projects 1.31 hours including the timing margin once training starts, with 2.22 GiB summed worker peak RSS. The recovered manifest hash is `f2628393217f509d4f6cfa4248b5e019da206f89fcdb285057ea71961e7611e8`. Its splits, configuration, and all 448 planned run rows match the first freeze. [Recovered gate log](results/phase2/a/gate0-24610968.log) · [Recovered manifest](results/phase2/a/manifest.json) · [Repeat CPU pilot](results/phase2/a/cpu_pilot.json).

The detached Euler monitor `toroidal-2a-24610968` sends milestone and failure updates to the project email address. The jobs continue independently of SSH. Validation is eligible for four-hour backfill with a 24-hour maximum.

The execution details follow [Branch A](PHASE2_BRANCH_A.md) and the [Phase II charter](PHASE2.md). [Implementation on Euler](notes/phase2/a/IMPLEMENTATION.md).

## Gate 0 correction

Initial Gate 0 job `24391967` passed six tests and failed the FP32 shifted-embedding Adam trajectory check. Four entries in the attention key-bias slice differed by more than the 0.0002 tolerance, with a maximum difference of 0.0006163. Key bias contributes a score shift constant across all unmasked keys for any fixed query and head. The implementation now cancels this term algebraically, retaining the affine tensor layout and parameter counts. This removes spurious roundoff gradients in the analytically null direction. The rerun adds a comparison against an additive reference with nonzero key bias. The first job froze no manifest and started no pilot or validation training.

## Original Gate 0 pilot

All seven checks passed on Euler, including FP64 and FP32 quotient checks, the shifted Adam trajectory, immediate masking and query readout, and exact replay after interruption. Both d=16 endpoints reached 100% exact joint accuracy on the 16-example train-only memorization probe. The eight concurrent pilot arms took 8.74–14.35 ms per update. The padded tranche projection was 1.63 hours excluding the scheduler wait, and summed worker peak RSS was 2.23 GiB. The maximum absolute parameter mismatch over the planned grid was 0.331%.

| Rank | Train groups / examples | Validation groups / examples | Test groups / examples |
|---|---:|---:|---:|
| 1 | 46 / 419 | 12 / 82 | 12 / 124 |
| 2 | 10,000 / 39,967 | 2,000 / 7,985 | 2,000 / 7,994 |
| 3 | 10,000 / 40,000 | 2,000 / 8,000 | 2,000 / 8,000 |

All ranks used split seed 240612. The frozen manifest SHA-256 is `35ac08bbfc4174cccfff577fa83837bb594726b6189e0a34e92079a30d032b9b`. It includes the vocabulary, class coverage, source hashes, and all 448 run configurations. [Manifest](results/phase2/a/attempt-24392256/manifest.json) · [CPU pilot](results/phase2/a/attempt-24392256/cpu_pilot.json) · [Correctness log](results/phase2/a/correctness.log) · [Parameter counts](results/phase2/a/parameter_counts.csv).

## Retrieve from a laptop

Use your GitHub credentials if the repository requires authentication.

```bash
git clone --branch phase2a https://github.com/plumsirawit/toroidal-ablation.git
```

From the ETH network or VPN, copy the current Euler manifest, pilot, logs and available run artifacts. Rerun the command to pick up new checkpoints as they appear. [Euler access](https://docs.hpc.ethz.ch/hardware/network/) · [Euler file transfers](https://docs.hpc.ethz.ch/support/faq/).

```bash
mkdir -p phase2a-euler
rsync -avP --include='/manifest.json' --include='/pilot.json' \
  --include='/logs/***' --include='/runs/***' --exclude='*' \
  spongnakintr@euler.ethz.ch:/cluster/home/spongnakintr/toroidal-ablation/outputs/phase2/a/ \
  phase2a-euler/
```

The compact validation report, tables, and figures are written to the Euler results directory. The same directory holds the current pilot and manifest after Gate 0. Use the run checkpoint indexes and their SHA-256 fields to verify downloaded packets.

```bash
rsync -avP spongnakintr@euler.ethz.ch:/cluster/home/spongnakintr/toroidal-ablation/results/phase2/a/ \
  phase2a-euler/results/
```
