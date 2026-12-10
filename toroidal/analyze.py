"""Analyze paired endpoint differences and render the requested figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import scipy
from scipy import stats


THRESHOLD = 0.05
TASK_TITLES = {"modular": "Addition modulo 97", "integer": "Ordinary addition"}
COLORS = ["#242832", "#345d9d", "#168492", "#498147", "#b96514", "#a54573"]
MEASURES = ("loss", "accuracy")


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def half_interval(values, comparisons=1):
    count = len(values)
    return float(stats.t.ppf(1 - 0.05 / (2 * comparisons), count - 1)
                 * np.std(values, ddof=1) / np.sqrt(count))


def holm(values):
    adjusted = np.empty(len(values))
    largest = 0.0
    for rank, index in enumerate(np.argsort(values)):
        largest = max(largest, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = largest
    return adjusted


def read_sweep(path, stage):
    manifest = read_json(path / "manifest.json")
    config = manifest["config"]
    rows = []
    curves = {}
    for record in read_json(path / "results.json"):
        task, k, seed = (record[key] for key in ("task", "k", "seed"))
        name = f"{task}-k{k:02d}-s{seed}"
        history = [json.loads(line) for line in (path / "logs" / f"{name}.jsonl").read_text().splitlines()]
        if history[-1]["step"] != record["steps"] or history[-1]["validation"] != record["validation"]:
            raise ValueError(f"Endpoint and trajectory disagree for {name}")
        best_validation = min(history, key=lambda row: row["validation"]["loss"])
        seen_norms = [line for line in history if line["gradient_norm_count"]]
        row = {
            "sweep": stage, "task": task, "k": k, "seed": seed,
            **{key: record[key] for key in (
                "d", "width", "depth", "batch_size", "steps", "budget_flops",
                "training_flops", "parameter_count", "training_seconds",
                "end_to_end_seconds", "peak_accelerator_bytes", "learning_rate", "weight_decay",
            )},
            **{f"{label}_{metric}": record[label][metric]
               for label in ("train", "validation", "test") for metric in MEASURES},
            "mean_gradient_norm": sum(line["gradient_norm_mean"] * line["gradient_norm_count"]
                                      for line in seen_norms) / record["steps"],
            "max_gradient_norm": max(line["gradient_norm_max"] for line in seen_norms),
            "best_logged_validation_loss": best_validation["validation"]["loss"],
            "best_logged_validation_step": best_validation["step"],
        }
        if (task, k, seed) in curves:
            raise ValueError(f"Duplicate run {name}")
        curves[(task, k, seed)] = history
        rows.append(row)
    expected = {(task, k, seed) for task in config["tasks"]
                for k in config["k_values"] for seed in config["seeds"]}
    if curves.keys() != expected:
        raise ValueError(f"Results at {path} do not match the configured sweep")
    return manifest, rows, curves


def summarize(rows, main_grid, tasks):
    by_key = {(row["task"], row["k"], row["seed"]): row for row in rows}
    comparisons = len(tasks) * (len(main_grid) - 1)
    summaries, paired_values, t_p, sign_p, primary_indices = [], [], [], [], []
    for task in tasks:
        for k in sorted({row["k"] for row in rows if row["task"] == task}):
            group = sorted((row for row in rows if row["task"] == task and row["k"] == k),
                           key=lambda row: row["seed"])
            item = {
                "task": task, "k": k, "d": group[0]["d"], "n": len(group),
                "sweep": group[0]["sweep"], "width": group[0]["width"],
                "parameter_count": group[0]["parameter_count"],
                "training_flops": group[0]["training_flops"],
                "steps": group[0]["steps"],
                "median_training_seconds": float(np.median([row["training_seconds"] for row in group])),
                "median_best_logged_validation_step": float(np.median(
                    [row["best_logged_validation_step"] for row in group])),
            }
            for metric in ("test_loss", "test_accuracy", "validation_loss", "best_logged_validation_loss"):
                data = [row[metric] for row in group]
                item[metric] = float(np.mean(data))
                item[f"{metric}_ci95_halfwidth"] = half_interval(data)
            differences = []
            for row in group:
                baseline = by_key[(task, 0, row["seed"])]
                gain = baseline["test_loss"] - row["test_loss"]
                differences.append(gain)
                paired_values.append({"task": task, "k": k, "seed": row["seed"],
                                      "loss_gain": gain,
                                      "accuracy_gain": row["test_accuracy"] - baseline["test_accuracy"]})
            item["paired_gain"] = float(np.mean(differences))
            size = comparisons if k in main_grid and k else 1
            halfwidth = half_interval(differences, size)
            item["paired_ci_low"] = item["paired_gain"] - halfwidth
            item["paired_ci_high"] = item["paired_gain"] + halfwidth
            item["paired_ci_kind"] = "simultaneous" if size > 1 else "pointwise"
            item["holm_t_p"] = None
            item["holm_sign_p"] = None
            if k in main_grid and k:
                centered = np.array(differences) - THRESHOLD
                t_p.append(stats.ttest_1samp(centered, 0, alternative="greater").pvalue)
                nonzero = np.count_nonzero(centered)
                sign_p.append(stats.binomtest(np.count_nonzero(centered > 0), nonzero,
                                             alternative="greater").pvalue if nonzero else 1.0)
                primary_indices.append(len(summaries))
            summaries.append(item)
    for index, t_value, sign_value in zip(primary_indices, holm(t_p), holm(sign_p), strict=True):
        summaries[index]["holm_t_p"] = float(t_value)
        summaries[index]["holm_sign_p"] = float(sign_value)
    return summaries, paired_values


def save(fig, target, name, legend_space=0.0):
    fig.tight_layout(rect=(0, legend_space, 1, 1), w_pad=2.0)
    for extension in ("pdf", "png"):
        fig.savefig(target / f"{name}.{extension}", dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def endpoint_plots(summary, target, tasks):
    figures = (
        ("01_test_loss", "Test cross-entropy (nats)", "test_loss"),
        ("02_test_accuracy", "Test accuracy", "test_accuracy"),
        ("06_paired_test_loss_gain", "Baseline − model test loss (nats)", "paired_gain"),
    )
    for name, label, metric in figures:
        fig, axes = plt.subplots(1, len(tasks), figsize=(10, 3.9), squeeze=False)
        for task, axis in zip(tasks, axes[0], strict=True):
            points = [row for row in summary if row["task"] == task]
            axis.set_title(TASK_TITLES[task])
            axis.set_xlabel("Toroidal fraction k/d")
            axis.set_ylabel(label)
            axis.set_xticks([0, .25, .5, .75, 1])
            if metric == "paired_gain":
                axis.axhline(0, color=COLORS[0], linewidth=0.8)
                axis.axhline(THRESHOLD, color="#976634", linewidth=1, linestyle="--")
            if metric == "test_accuracy":
                axis.yaxis.set_major_formatter(PercentFormatter(1))
            for sweep, style in (("extension", "#a5acb6"), ("main", COLORS[1])):
                selected = [row for row in points if row["sweep"] == sweep]
                if not selected:
                    continue
                x = [row["k"] / row["d"] for row in selected]
                y = [row[metric] for row in selected]
                if metric == "paired_gain":
                    error = [[row[metric] - row["paired_ci_low"] for row in selected],
                             [row["paired_ci_high"] - row[metric] for row in selected]]
                else:
                    error = [row[f"{metric}_ci95_halfwidth"] for row in selected]
                axis.errorbar(x, y, yerr=error, color=style, linestyle="none",
                              marker="o", markersize=4 if sweep == "main" else 2.5,
                              capsize=2, elinewidth=1, zorder=3 if sweep == "main" else 2)
        main_label = "Primary grid, pointwise 95% intervals"
        if metric == "paired_gain":
            main_label = "Primary grid, simultaneous 95% intervals"
        handles = [Line2D([], [], color=COLORS[1], marker="o", linestyle="none", label=main_label)]
        if any(row["sweep"] == "extension" for row in summary):
            handles.append(Line2D([], [], color="#a5acb6", marker="o", linestyle="none",
                                  label="Exploratory grid, pointwise 95% intervals"))
        if metric == "paired_gain":
            handles.append(Line2D([], [], color="#976634", linestyle="--", label="0.05-nat threshold"))
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8)
        save(fig, target, name, legend_space=0.15)


def curve_plots(curves, main_grid, target, tasks):
    groups = {}
    for (task, k, _seed), records in curves.items():
        groups.setdefault((task, k), []).append(records)
    colors = dict(zip(main_grid, COLORS, strict=True))
    figure_specs = (
        ("03_loss_over_steps", ("train", "validation"), "step", "Optimizer steps"),
        ("04_validation_over_compute", ("validation",), "training_flops", "Estimated training GFLOPs"),
    )
    for name, splits, x_key, x_label in figure_specs:
        fig, axes = plt.subplots(len(splits), len(tasks), figsize=(10, 3.55 * len(splits)), squeeze=False)
        for i, split in enumerate(splits):
            for j, task in enumerate(tasks):
                axis = axes[i, j]
                if i == 0:
                    axis.set_title(TASK_TITLES[task])
                axis.set_ylabel(f"{split.capitalize()} loss (nats)")
                if i == len(splits) - 1:
                    axis.set_xlabel(x_label)
                for (group_task, k), histories in sorted(groups.items(),
                                                         key=lambda entry: entry[0][1] in main_grid):
                    if group_task != task:
                        continue
                    x = [row[x_key] for row in histories[0]]
                    if x_key == "training_flops":
                        x = np.array(x) / 1e9
                    y = np.mean([[row[split]["loss"] for row in history] for history in histories], axis=0)
                    primary = k in colors
                    axis.plot(x, y, color=colors.get(k, "#a5acb6"),
                              alpha=1.0 if primary else 0.35, linewidth=1.5 if primary else 0.7)
        legend = [Line2D([], [], color=colors[k], label=f"k = {k}") for k in main_grid]
        if any(k not in main_grid for _, k in groups):
            legend.append(Line2D([], [], color="#a5acb6", label="Exploratory values"))
        fig.legend(handles=legend, frameon=False, loc="lower center", ncol=7, fontsize=8)
        save(fig, target, name, legend_space=0.15 if len(splits) == 1 else 0.08)


def resource_plot(summary, target, tasks):
    fig, axes = plt.subplots(2, len(tasks), figsize=(10, 6.9), squeeze=False)
    for j, task in enumerate(tasks):
        axes[0, j].set_title(TASK_TITLES[task])
        points = [row for row in summary if row["task"] == task]
        for i, (key, label) in enumerate((
            ("median_training_seconds", "Median training time (s)"),
            ("parameter_count", "Trainable parameters"),
        )):
            axis = axes[i, j]
            axis.set_ylabel(label)
            for sweep, color in (("extension", "#a5acb6"), ("main", COLORS[1])):
                subset = [row for row in points if row["sweep"] == sweep]
                axis.scatter([row["k"] / row["d"] for row in subset], [row[key] for row in subset],
                             color=color, s=23 if sweep == "main" else 12)
            axis.set_xticks([0, .25, .5, .75, 1])
            if i == 1:
                axis.set_xlabel("Toroidal fraction k/d")
    handles = [Line2D([], [], color=COLORS[1], marker="o", linestyle="none", label="Primary grid")]
    if any(row["sweep"] == "extension" for row in summary):
        handles.append(Line2D([], [], color="#a5acb6", marker="o", linestyle="none", label="Exploratory grid"))
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=2, fontsize=8)
    save(fig, target, "05_runtime_and_parameters", legend_space=0.07)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, rows, curves = read_sweep(args.main, "main")
    extension = None
    if args.extension:
        extension, extra_rows, extra_curves = read_sweep(args.extension, "extension")
        if curves.keys() & extra_curves.keys():
            raise ValueError("The primary and extension grids overlap")
        for key in ("split_hash", "source_hash"):
            if manifest[key] != extension[key]:
                raise ValueError(f"The sweep manifests disagree on {key}")
        for key, value in manifest["config"].items():
            if key != "k_values" and value != extension["config"][key]:
                raise ValueError(f"The sweep configs disagree on {key}")
        rows.extend(extra_rows)
        curves.update(extra_curves)
    tasks = manifest["config"]["tasks"]
    grid = manifest["config"]["k_values"]
    summary, paired = summarize(rows, grid, tasks)
    args.output.mkdir(exist_ok=True, parents=True)
    write_csv(args.output / "final_metrics.csv", rows)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "paired_differences.csv", paired)
    metadata = {"main": manifest, "extension": extension, "threshold_nats": THRESHOLD,
                "analysis_versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                                      "matplotlib": matplotlib.__version__}}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    matplotlib.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                               "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .2,
                               "pdf.fonttype": 42})
    endpoint_plots(summary, args.output, tasks)
    curve_plots(curves, grid, args.output, tasks)
    resource_plot(summary, args.output, tasks)


if __name__ == "__main__":
    main()
