"""Generate validation-only trajectory plots and descriptive Phase 2A tables."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.phase2a_embedding_diagnostics import diagnostic_rows
from toroidal.phase2.a.export import csv_rows
from toroidal.phase2.a.study import DEFAULT_OUTPUT, ROOT, load_data, read_json


def accuracy_baselines(output, manifest, tasks):
    rows = []
    for task in tasks:
        splits = manifest["data"]["tasks"][task]
        _, train = load_data(output, task, "train", splits["train"]["hash"])
        _, validation = load_data(output, task, "validation", splits["validation"]["hash"])
        classes = len(splits["train"]["frequency"][0])
        modes = train.mode(dim=0).values
        correct = validation == modes
        rows.append(dict(task=task, uniform_component=1 / classes,
                         uniform_joint=classes ** -train.shape[1],
                         train_marginal_mode_vector=" ".join(map(str, modes.tolist())),
                         marginal_mode_validation_component=" ".join(
                             f"{value:.6f}" for value in correct.float().mean(dim=0)),
                         marginal_mode_validation_joint=correct.all(dim=1).float().mean().item()))
    return rows


def grouped_curves(destination, rows, tasks, x_axis, y_axis, filename):
    fig, panels = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["k"], row["step"]].append(row)
    for task, panel in zip(tasks, panels.flat):
        for k in (0, 2):
            series = sorted((step, samples) for (name, width, step), samples in groups.items()
                            if task == name and width == k)
            x = np.array([mean(sample[x_axis] for sample in samples) for _, samples in series])
            y = np.array([[sample[y_axis] for sample in samples] for _, samples in series])
            panel.plot(x, y.mean(axis=1), label=f"k = {k}")
            panel.fill_between(x, y.min(axis=1), y.max(axis=1), alpha=0.12)
        panel.set(title=task, xlabel=x_axis.replace("_", " "), ylabel=y_axis.replace("_", " "))
        panel.legend()
    fig.savefig(destination / filename, dpi=140)
    plt.close(fig)


def main():
    destination = ROOT / "results/phase2/a"
    manifest = read_json(DEFAULT_OUTPUT / "manifest.json")
    tasks = manifest["config"]["tasks"]
    with (destination / "per_run.csv").open() as stream:
        runs = {row["id"]: row for row in csv.DictReader(stream) if row["tranche"] == "True"}
    expected = {spec["id"] for spec in manifest["runs"] if spec["tranche"]}
    if set(runs) != expected or any(run["state"] != "complete_validation_only" for run in runs.values()):
        raise RuntimeError("A complete validation-only tranche is required")

    specs = [spec for spec in manifest["runs"] if spec["tranche"]]
    coherence, ranks, query = diagnostic_rows(DEFAULT_OUTPUT, manifest, specs)
    csv_rows(destination / "embedding_coherence.csv", coherence)
    csv_rows(destination / "embedding_character_ranks.csv", ranks)
    csv_rows(destination / "query_diagnostics.csv", query)
    baselines = accuracy_baselines(DEFAULT_OUTPUT, manifest, tasks)
    csv_rows(destination / "accuracy_baselines.csv", baselines)

    pair_index = {(run["task"], run["k"], run["seed"]): run for run in runs.values()}
    paired = []
    for task in tasks:
        for seed in manifest["config"]["seeds"]:
            baseline, periodic = [pair_index[task, str(k), str(seed)] for k in (0, 2)]
            paired.append(dict(task=task, seed=seed, d=16, k=2,
                               loss_gain=float(baseline["validation_loss"]) - float(periodic["validation_loss"]),
                               baseline_joint=float(baseline["validation_joint"]),
                               periodic_joint=float(periodic["validation_joint"])))
    csv_rows(destination / "validation_paired_seeds.csv", paired)

    curves = []
    with (destination / "learning_curves.csv").open() as stream:
        for row in csv.DictReader(stream):
            run = runs[row["id"]]
            curves.append(dict(task=run["task"], k=int(run["k"]), step=int(row["step"]),
                               dense_training_gflops=int(run["dense_training_flops_per_example"])
                               * int(row["examples"]) / 1e9,
                               validation_loss=float(row["validation_loss"]),
                               validation_joint=float(row["validation_joint"])))

    grouped_curves(destination, curves, tasks, "step", "validation_loss", "validation_loss_by_update.png")
    grouped_curves(destination, curves, tasks, "dense_training_gflops", "validation_joint",
                   "validation_accuracy_by_compute.png")
    lines = ["# First validation tranche", "",
             "All 64 scheduled trajectories completed 30,000 updates. Shaded bands in the figures "
             "show the observed seed range. Every metric below uses validation labels or the training labels "
             "used to fit the frequency baseline.", "",
             "| Task | Uniform joint | Frequency baseline joint | k=0 joint | k=2 joint | Mean paired loss gain |",
             "|---|---:|---:|---:|---:|---:|"]
    for baseline in baselines:
        task = baseline["task"]
        pairs = [row for row in paired if row["task"] == task]
        lines.append(
            f"| {task} | {baseline['uniform_joint']:.4f} | {baseline['marginal_mode_validation_joint']:.4f}"
            f" | {mean(row['baseline_joint'] for row in pairs):.4f}"
            f" | {mean(row['periodic_joint'] for row in pairs):.4f}"
            f" | {mean(row['loss_gain'] for row in pairs):+.4f} |")
    lines.extend(["", "Reported loss gains are descriptive validation differences in nats per component. "
                  "The 48 primary contrasts require a separate held-out evaluation of the full study."])

    lines.extend(["", "Embedding tables report maximum character coherence for harmonics 1–16 "
                  "and variance-normalized Fourier power for real coordinates. Each geometry uses "
                  "a maximum statistic over its own coordinates, harmonics and characters under 256 "
                  "shuffled token assignments, with a plus-one p-value. These are within-table probes. "
                  "The combined significant rank pools frequencies from the two within-table tests. "
                  "Coherent embeddings alone do not establish that the model learned the sum algorithm."])
    (destination / "VALIDATION.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
