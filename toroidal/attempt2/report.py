"""Audit a resolved evaluation and render Attempt 2 reports."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import shutil
from statistics import mean

from .checkpoint import create_index
from .protocol import read_json


def table_data(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def audit(root, manifest, evaluation):
    config = manifest["config"]
    expected = {row["run_id"]: row for row in read_json(root / "plan.json")
                if evaluation["tranche"] in ("all", row["tranche"])}
    found = set()
    log_count = len({0, config["stopping"]["steps"], *config["milestones"],
                     *range(0, config["stopping"]["steps"], config["log_every"])})
    for row in evaluation["runs"]:
        key = row["run_id"]
        spec = expected[key]
        assert key not in found and all(row[field] == value for field, value in spec.items()), key
        found.add(key)
        assert row["batch_hash"] == manifest["batch_hashes"][str(row["seed"])], key
        assert row["terminal"]["examples_processed"] == row["steps"] * row["batch_size"], key
        assert row["terminal"]["flops"] == row["steps"] * row["flops_per_step"], key
        folder = root / "runs" / key
        with gzip.open(folder / row["curve"], "rt") as stream:
            logs = [json.loads(line) for line in stream]
        assert len(logs) == log_count and logs[-1]["step"] == row["steps"], key
        assert all("test" not in log for log in logs), key
        assert sum(log["gradient_norm"]["updates"] for log in logs[1:]) == row["steps"], key
        assert not any(log["gradient_norm"]["nonfinite"] for log in logs[1:]), key
        validated = min(logs, key=lambda log: log["validation"]["loss"])
        assert validated["step"] == row["best_validation_step"] == row["best"]["step"], key
        for endpoint in ("terminal", "best"):
            assert (folder / row[f"{endpoint}_checkpoint"]).is_file(), key
        for step in {0, *config["milestones"]}:
            assert (folder / row["attempt"] / "checkpoints" / f"{step:05d}.pt").is_file(), key
    failed = set(evaluation["failed"])
    assert found.isdisjoint(failed) and found | failed == expected.keys()
    return len(found)


def number(value):
    return f"{float(value):.3f}" if value not in (None, "") else "—"


def best_grid_markdown(summary):
    grouped = defaultdict(list)
    for row in summary:
        grouped[row["task"], int(row["d"])].append(row)
    lines = [
        "| Task | d | Euclidean loss | Best periodic k | Periodic loss | Gain | Simultaneous 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (task, d), rows in grouped.items():
        base = next((row for row in rows if row["k"] == "0"), None)
        candidates = [row for row in rows if row["k"] != "0"]
        if not base or not candidates:
            continue
        best = min(candidates, key=lambda row: float(row["terminal_test_loss"]))
        ci = f"[{number(best['simultaneous_low'])}, {number(best['simultaneous_high'])}]"
        lines.append(f"| {task} | {d} | {number(base['terminal_test_loss'])} | {best['k']} | "
                     f"{number(best['terminal_test_loss'])} | {number(best['gain'])} | {ci} |")
    return "\n".join(lines)


def diagnostic_markdown(diagnostic):
    groups = defaultdict(list)
    for row in diagnostic:
        key = (int(row["k"]), row["initialization"], float(row["rate"]))
        groups[key].append(row)
    header = ["| k | Initializer | LR | Seeds | Train accuracy | Test accuracy | Test loss |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for (k, init, rate), rows in sorted(groups.items()):
        train, test, loss = [mean(float(row[field]) for row in rows) for field in
                             ("train_accuracy", "terminal_accuracy", "terminal_loss")]
        header.append(f"| {k} | {init} | {rate:g} | {len(rows)} | {train:.1%} | {test:.1%} | {loss:.3f} |")
    return "\n".join(header)


def results_narrative(summary):
    support = [row for row in summary if row["classification"] == "meaningful gain"]
    harm = [row for row in summary if row["classification"] == "harm"]
    if support:
        lines = ["The supported practical gains were:", ""] + [
            f"- {row['task']}, d={row['d']}, k={row['k']}, mean paired gain {number(row['gain'])} nats "
            f"and simultaneous interval [{number(row['simultaneous_low'])}, {number(row['simultaneous_high'])}]."
            for row in support]
    else:
        lines = ["The evaluated results did not establish a practical gain with the planned interval rule."]
    lines += ["", f"{len(harm)} evaluated contrasts had simultaneous intervals entirely below zero."]
    return "\n".join(lines), bool(support)


def report_text(root, manifest, status, summary, diagnostic, coherence_index, per_run):
    config = manifest["config"]
    steps = config["stopping"]["steps"]
    conclusions, supported = results_narrative(summary)
    counts = Counter(row["classification"] for row in summary if row["k"] != "0")
    labels = ", ".join(f"{count} {label}" for label, count in sorted(counts.items()))
    periodic = [row for row in coherence_index if row["step"] == str(steps) and row["table_adjusted_p"]]
    p_small = sum(float(row["table_adjusted_p"]) <= .05 for row in periodic)
    primary_runs = [row for row in per_run if row["tranche"] != "diagnostic"]
    best_at_start = sum(int(row["best_validation_step"]) == 0 for row in primary_runs)
    max_mismatch = max((abs(float(row["relative_parameter_mismatch"])) for row in primary_runs), default=0)
    best_test_gain = sum(float(row["best_test_loss"]) < float(row["terminal_test_loss"])
                         for row in primary_runs)
    next_step = ("A fresh, separately frozen split and seed study would test the benefit independently."
                 if supported else "A further mechanistic study could distinguish learning dynamics, "
                 "phase structure, and readout behavior while holding the architecture fixed.")
    result = f"""# Phase I Attempt 2 results

**{status['evaluated']:,} of {status['planned']:,} planned runs evaluated.**
This report covers the {status['tranche']} tranche. It contains
{len(status['failures'])} recorded failures.

Attempt 2 used the original operand pairs, split and eight seeds and
changed the optimizer and stopping protocol. The previous test results
informed the design, so this is exploratory reuse of one split.
See [the specification](PHASE1_ATTEMPT2.md) and the
[implementation and pilot record](notes/attempt2/IMPLEMENTATION.md).

## Protocol and verification

Two separate categorical embeddings sum into the lifted state. The three
residual blocks and linear classifier read the original sine–cosine features
with intrinsic dimension d and feature dimension d+k. Width matching uses
the original Euclidean width 128 within each task and dimension.

All completed runs used {steps:,} zero-decay Adam updates, batch size 256,
FP32, and the common validation logging schedule. The primary outcome is
terminal test cross-entropy. The validation-selected checkpoint uses
minimum validation cross-entropy, with ties assigned to the earliest step.
The largest absolute within-task-and-dimension parameter mismatch was
{max_mismatch:.3%} among evaluated main runs.

The audit checked sampled-batch fingerprints, successful update counts,
analytical compute, selection, checkpoint availability, and test-set
isolation in training logs. The [correctness transcript](results/attempt2/correctness.log)
records invariant and optimizer-trajectory errors.

## Main results

The interval procedure retains the {config['primary_family_size']} planned comparisons.
The table gives observed mean rankings among evaluated periodic settings
with available baselines. The results tables include all evaluated
configurations and every available paired seed difference.

{best_grid_markdown(summary)}

{conclusions}

Simultaneous interval classifications were {labels or 'unavailable'}.
A bound below 0.05 nats excludes a benefit of that size under the interval
model. The sign-test sensitivity has limited power with eight paired seeds
and a Holm correction over the planned family.

The validation rule selected initialization in {best_at_start:,} of
{len(primary_runs):,} evaluated main runs. The selected checkpoint had lower
test loss than the terminal checkpoint in {best_test_gain:,} runs. The
per-configuration table reports the fractions reaching 50%, 90%, and 99%
terminal test accuracy, and per-run tables retain both endpoints.

## Initialization and learning-rate diagnostic

This separate modular-addition comparison uses one-dimensional models.
Gaussian runs at 0.003 come from the main sweep. Uniform phase initialization
changes only the periodic phase entries with other weights held fixed for
a paired seed. The diagnostic table is descriptive.

{diagnostic_markdown(diagnostic)}

## Representation diagnostics

At the terminal checkpoint, {p_small:,} of {len(periodic):,} analyzed
periodic embedding tables had a within-table shuffled-token p-value
at most 0.05. This adjustment is within each table and checkpoint. The
spectral index also records zero-frequency concentration, dominant
frequencies, and the largest shared nonzero score at a common coordinate.
Low coherence leaves distributed or nonlinear solutions possible.

The named spectral arrays provide periodic spectra, shuffled-token maxima,
and normalized real-coordinate spectra with variance flags. Small-dimension
figures use seeds at the best, median and worst validation ranks within
condition. The latent comparison table reports quotient-aware distances and
classifier prediction diversity for selected modular models.

## Limitations and conclusion

These intervals quantify training-seed variability on one fixed split.
Matching update counts produces different compute costs, and the difference
from Attempt 1 reflects both the optimizer and the stopping rule. The
common validation-step comparison uses available archived logs.

{next_step}

## Reproduce and inspect

The durable artifact root is {root}. The analysis directory contains
endpoint figures, paired contrasts, the heatmap, learning curves versus
updates and compute, per-seed scatter, resource and norm plots, spectral
data and plots, and the targeted diagnostic figure. Checkpoints and
compressed JSONL trajectories are under its runs directory.

The frozen [manifest](results/attempt2/manifest.json) and
[plan](results/attempt2/plan.json) record the source revision, settings, pilot,
provenance, commands, and run IDs.
"""
    if manifest["deviations"]:
        result += "\n## Deviations\n\n" + "\n".join(f"- {x}" for x in manifest["deviations"]) + "\n"
    if status["failures"]:
        result += "\n## Failed runs\n\n" + "\n".join(f"- {x}" for x in status["failures"]) + "\n"
    return result


def copy_atomically(source, destination):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tranche", default="all")
    parser.add_argument("--repository", type=Path)
    args = parser.parse_args()
    root = args.root
    analysis = root / "analysis"
    manifest = read_json(root / "manifest.json")
    evaluation = read_json(root / f"evaluation-{args.tranche}.json")
    audited = audit(root, manifest, evaluation)
    status = read_json(analysis / "analysis_status.json")
    assert status["evaluated"] == audited and status["tranche"] == evaluation["tranche"]
    summary = table_data(analysis / "summary.csv")
    diagnostic = table_data(analysis / "initialization_learning_rate.csv")
    spectra = table_data(analysis / "embedding_spectra_index.csv")
    assert not audited or spectra, "Missing representation diagnostics"
    per_run = table_data(analysis / "per_run.csv")
    report = report_text(root, manifest, status, summary, diagnostic, spectra, per_run)
    index = create_index(root, analysis / "checkpoint-index.csv", verify=True)
    report += f"""
## Checkpoint archive

The machine-readable checkpoint index is {analysis / 'checkpoint-index.csv'}.
Paths in the index are relative to {root}. The index lists the run, attempt,
step, checkpoint roles, model and Adam paths, file sizes, SHA-256 hashes,
and frozen batch-order fingerprint. It covers initialization, all six
milestones, validation-selected checkpoints, and retained interrupted attempts.

The archive contains {index['weights']:,} model checkpoints, of which
{index['with_adam']:,} have Adam sidecars. {index['trained_with_complete_adam']:,}
of {index['trained_runs']:,} trained runs have complete Adam archives.
Older positive-step checkpoints without Adam state are marked explicitly.
The checkpoint amendment changed artifact retention after training had
begun. Previously completed runs were preserved and were never retrained
to reconstruct Adam moments. The original frozen training settings remain
in effect.
"""
    (analysis / "REPORT-ATTEMPT2.md").write_text(report)
    conclusions, _ = results_narrative(summary)
    (analysis / "SCIENTIFIC-NOTE.md").write_text(
        f"# Phase I Attempt 2 scientific note\n\n{audited:,} runs evaluated across the documented "
        "grid with the unchanged architecture, zero-decay Adam and fixed updates. "
        "This is exploratory reuse of the original split and seeds.\n\n"
        f"{conclusions}\n\n{best_grid_markdown(summary)}\n")
    if args.repository:
        repo = args.repository
        results = repo / "results/attempt2"
        for name in ("summary.csv", "per_run.csv", "paired_seeds.csv",
                     "initialization_learning_rate.csv", "attempt1_terminal_comparison.csv",
                     "analysis_status.json", "checkpoint-index.json"):
            if (analysis / name).is_file():
                copy_atomically(analysis / name, results / name)
        copy_atomically(analysis / "REPORT-ATTEMPT2.md", repo / "REPORT-ATTEMPT2.md")
        copy_atomically(analysis / "SCIENTIFIC-NOTE.md", repo / "notes/attempt2/SCIENTIFIC-NOTE.md")
    print(f"Audited {audited} complete runs and generated the Attempt 2 reports", flush=True)


if __name__ == "__main__":
    main()
