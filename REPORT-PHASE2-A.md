# Phase II Branch A status on Euler

Phase 2A tests whether periodic token coordinates help a transformer fit categorical modular sequence accumulation at fixed intrinsic dimension and approximately matched parameter count. The first tranche covers all four tasks, d=16, k in {0, 2}, and all eight protocol seeds. It uses 64 of the 448 planned trajectories, with eight CPUs and 32 GB RAM on Euler. Test evaluation, the remaining 384 runs, and confirmatory intervals are held at the approval gate.

The first validation tranche finished on 12 December 2026. All 64 trajectories reached 30,000 optimizer steps. Slurm job `24610976` took 53 minutes and 7 seconds, and the summary job completed successfully. Test evaluation and the remaining 384 trajectories are outside this tranche. [Validation summary](results/phase2/a/VALIDATION.md) · [All run states](results/phase2/a/per_run.csv).

## Validation outcomes

The two arms used d=16 and differed in periodic width and its matched feed-forward width. Joint accuracy requires all output components to be correct. Paired loss gain is the terminal validation cross-entropy for k=0 minus that for k=2, in nats per component.

| Task | Uniform joint | k=0 joint | k=2 joint | Mean paired loss gain |
|---|---:|---:|---:|---:|
| A-mod-1 | 20.00% | 2.90% | 11.28% | +5.7325 |
| A-mod-2 | 4.00% | 89.02% | 3.87% | −1.4561 |
| A-mod-3 | 0.80% | 0.72% | 0.73% | +0.1454 |
| A-add-3 | 0.02% | 99.92% | 96.99% | −0.0668 |

- **Rank-1 modular addition.** Both arms reached 100% mean joint training accuracy and severe validation overfit. Mean terminal validation cross-entropy was 23.78 for k=0 and 18.05 for k=2, versus 1.639 and 1.620 at the respective best validation checkpoints. Terminal accuracy for both arms fell below uniform guessing.
- **Rank-2 modular addition.** The Euclidean arm had lower terminal validation loss in all eight paired seeds. The two-periodic-coordinate arm was near uniform guessing on both train and validation. Operand-reversal joint agreement ranged from 94.1% to 100% for k=0 and from 18.4% to 61.7% for k=2 on the fixed validation probe.
- **Rank-3 modular addition.** Both arms were near uniform joint accuracy on validation. k=2 had lower terminal validation loss in all eight paired seeds, while mean training joint accuracy was 22.6% for k=0 and 20.5% for k=2.
- **Ordinary rank-3 addition.** Both arms had high mean terminal validation accuracy. One k=2 seed fell to 77.94% joint accuracy, accounting for most of the mean terminal loss gap. Its earliest best validation checkpoint had cross-entropy 0.00025 nats per component.

The first tranche shows a consistent Euclidean advantage on rank-2 modular addition and gives weak or mixed evidence for a useful toroidal advantage across the tested benchmarks. These are descriptive comparisons at one width pair on the frozen validation split. [Paired seeds](results/phase2/a/validation_paired_seeds.csv) · [Learning curves](results/phase2/a/validation_loss_by_update.png) · [Accuracy by compute](results/phase2/a/validation_accuracy_by_compute.png) · [Query diagnostics](results/phase2/a/query_diagnostics.csv).

## Validation launch failure and recovery

Gate 0 job `24392254` completed. Validation job `24392256` failed while the worker pool was starting because Python's spawn context could not unpickle the training function from the package's `__main__` module. No worker entered training and no checkpoints were produced. Slurm cancelled dependent summary job `24392260`.

The worker entry point now lives in the importable training module. Gate 0 includes a two-update smoke run using the same worker pool as the CLI and verifies the two resulting checkpoints in an isolated directory. The protocol, model, split, and run grid are unchanged. The original manifest, CPU pilot, empty run inventory, and failure log are preserved. [First validation attempt](results/phase2/a/attempt-24392256).

| Recovery stage | Slurm job | Start condition |
|---|---:|---|
| Gate 0 and spawned-worker smoke test | 24610968 | Euler scheduler |
| 64-run validation tranche | 24610976 | Gate 0 succeeds |
| Validation report and diagnostics | 24610977 | All 64 trajectories finish |

The recovered gate passed all seven checks and the spawned-worker smoke run wrote both expected checkpoints. The repeat pilot projects 1.31 hours including the timing margin once training starts, with 2.22 GiB summed worker peak RSS. The recovered manifest hash is `f2628393217f509d4f6cfa4248b5e019da206f89fcdb285057ea71961e7611e8`. Its splits, configuration, and all 448 planned run rows match the first freeze. [Recovered gate log](results/phase2/a/gate0-24610968.log) · [Recovered manifest](results/phase2/a/manifest.json) · [Repeat CPU pilot](results/phase2/a/cpu_pilot.json).

The detached monitor reported each eight-run wave, and the Euler relay accepted the final validation email on 12 December at 18:56 CET. The Slurm fallback exited successfully. [Email supervisor source](scripts/phase2a_email_supervisor.py).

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

## Archive before removing the Euler checkout

Clone the `phase2a` branch for the code, frozen configuration, compact results, figures, and backup checksum list.

```bash
git clone --branch phase2a https://github.com/plumsirawit/toroidal-ablation.git
```

The Euler audit verified all 2,761 checkpoint packets and all 12 frozen dataset splits. The verified backup is about 1.4 GB. From a laptop on the ETH network or VPN, copy the run archive and the exact dataset files. Preserve `runs/` as a directory because each of its 64 run directories contains checkpoint indexes, model and optimizer packets, learning curves and detailed probes. The smaller directories preserve logs, the first failed attempt, and the email audit. The CPU environment and dependency cache can be recreated later. [Environment specification](results/phase2/a/cpu-environment.txt) · [Euler access and file transfers](https://docs.hpc.ethz.ch/support/faq/).

```bash
remote='spongnakintr@euler.ethz.ch:/cluster/home/spongnakintr/toroidal-ablation/outputs/phase2/a'
mkdir -p phase2a-euler
scp -r "$remote/runs" "$remote/data" "$remote/logs" \
  "$remote/attempt-24392256" "$remote/supervision" \
  "$remote/manifest.json" "$remote/pilot.json" phase2a-euler/
```

Verify the copy before deleting the Euler checkout. The checksum paths are relative to the backup root. Use `shasum` on macOS or `sha256sum -c` with the same list on Linux. [Backup SHA-256 list](results/phase2/a/euler-backup.sha256) · [Archive audit](results/phase2/a/archive-audit.json).

```bash
(cd phase2a-euler && shasum -a 256 -c ../toroidal-ablation/results/phase2/a/euler-backup.sha256)
```

Earlier attempt artifacts are described in [Attempt 1](REPORT.md), [Attempt 2](REPORT-ATTEMPT2.md) and [Attempt 3](REPORT-ATTEMPT3.md). Those checkpoints reside outside this Phase 2A checkout and have separate archival paths.
