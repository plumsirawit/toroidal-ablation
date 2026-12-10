"""Seed-paired analysis and figures for a frozen Attempt 2 evaluation."""

import argparse
from collections import defaultdict
import csv
import gzip
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy import stats

from .protocol import read_json, write_json


TASK_NAMES = {"modular": "Addition modulo 97", "integer": "Ordinary addition"}
BASE = "#22262c"
MAIN = "#245b91"
SECOND = "#1c7968"
HIGHLIGHT = "#a45726"
MISSING = "#e9edf1"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval(values, family=1):
    if len(values) < 2:
        return (None, None)
    mean = np.mean(values)
    half = stats.t.ppf(1 - .05 / (2 * family), len(values) - 1) * stats.sem(values)
    return (float(mean - half), float(mean + half))


def holm(values, family):
    largest = 0.0
    output = {}
    for rank, (key, raw) in enumerate(sorted(values.items(), key=lambda pair: pair[1])):
        largest = max(largest, min(1.0, (family - rank) * raw))
        output[key] = largest
    return output


def metrics_rows(runs):
    rows = []
    for run in runs:
        row = {key: run[key] for key in (
            "run_id", "tranche", "task", "seed", "d", "k", "steps", "width",
            "parameter_count", "relative_parameter_mismatch", "learning_rate",
            "init", "best_validation_step", "best_validation_gap", "end_to_end_seconds",
            "terminal_checkpoint", "best_checkpoint",
        )}
        row.update(train_seconds=run["terminal"]["training_seconds"], flops=run["terminal"]["flops"],
                   gpu_allocated_peak_bytes=run["terminal"].get("gpu_allocated_peak_bytes"),
                   gpu_reserved_peak_bytes=run["terminal"].get("gpu_reserved_peak_bytes"))
        for endpoint in ("terminal", "best"):
            for split in ("train", "validation", "test"):
                data = run["test"][endpoint] if split == "test" else run[endpoint][split]
                for metric in ("loss", "accuracy", "margin_mean", "logit_rms"):
                    row[f"{endpoint}_{split}_{metric}"] = data[metric]
                row[f"{endpoint}_{split}_margin_median"] = data["margin_quantiles"][2]
                row[f"{endpoint}_{split}_margin_positive_fraction"] = data["margin_positive_fraction"]
            row[f"{endpoint}_classifier_weight_norm"] = run[endpoint]["classifier_weight_norm"]
        latent = run["terminal"]["latent"]["validation"][-1]
        row["terminal_real_latent_rms"] = latent["real_coordinate_rms"]
        row["terminal_periodic_feature_rms"] = latent.get("periodic_feature_rms")
        row["terminal_gradient_norm_mean"] = run["terminal"]["gradient_norm"]["mean"]
        rows.append({**row, "overhead_seconds": run["end_to_end_seconds"] - run["terminal"]["training_seconds"]})
    return rows


def task_geometry(row):
    return row["task"], row["d"], row["k"]


def comparisons(rows, family, threshold):
    main = [row for row in rows if row["tranche"] != "diagnostic"]
    geometries = defaultdict(list)
    baseline = {}
    for row in main:
        geometries[task_geometry(row)].append(row)
        if row["k"] == 0:
            baseline[row["task"], row["d"], row["seed"]] = row
    summaries, paired, signs = [], [], {}
    for key, group in sorted(geometries.items()):
        task, d, k = key
        item = {"task": task, "d": d, "k": k, "k_over_d": k / d, "n": len(group)}
        for metric in ("terminal_test_loss", "terminal_test_accuracy", "best_test_loss",
                       "best_test_accuracy", "terminal_test_margin_mean", "terminal_test_logit_rms",
                       "terminal_classifier_weight_norm", "train_seconds", "overhead_seconds"):
            data = [row[metric] for row in group]
            item[metric] = float(np.mean(data))
            item[f"{metric}_ci_low"], item[f"{metric}_ci_high"] = interval(data)
        for metric in ("terminal_real_latent_rms", "terminal_periodic_feature_rms",
                       "terminal_gradient_norm_mean", "gpu_allocated_peak_bytes"):
            selected = [row[metric] for row in group if row[metric] is not None]
            item[metric] = float(np.mean(selected)) if selected else None
        for accuracy in (.5, .9, .99):
            item[f"fraction_ge_{accuracy:g}"] = float(np.mean([r["terminal_test_accuracy"] >= accuracy for r in group]))
        item["best_at_zero"] = sum(row["best_validation_step"] == 0 for row in group)
        item["parameter_count"] = group[0]["parameter_count"]
        item["flops"] = group[0]["flops"]
        differences = []
        for row in group:
            reference = baseline.get((task, d, row["seed"]))
            if reference is None:
                continue
            sample = {"task": task, "d": d, "k": k, "seed": row["seed"],
                      "terminal_gain": reference["terminal_test_loss"] - row["terminal_test_loss"],
                      "accuracy_gain": row["terminal_test_accuracy"] - reference["terminal_test_accuracy"],
                      "best_gain": reference["best_test_loss"] - row["best_test_loss"]}
            differences.append(sample)
            if k:
                paired.append(sample)
        losses = [row["terminal_gain"] for row in differences]
        item["n_pairs"] = len(losses)
        item["gain"] = float(np.mean(losses)) if losses else None
        item["gain_sd"] = float(np.std(losses, ddof=1)) if len(losses) > 1 else None
        item["gain_median"] = float(np.median(losses)) if losses else None
        item["point_low"], item["point_high"] = interval(losses)
        item["simultaneous_low"], item["simultaneous_high"] = interval(losses, family)
        accuracy_gains = [row["accuracy_gain"] for row in differences]
        item["accuracy_gain"] = float(np.mean(accuracy_gains)) if accuracy_gains else None
        item["accuracy_gain_low"], item["accuracy_gain_high"] = interval(accuracy_gains)
        item["best_gain"] = float(np.mean([r["best_gain"] for r in differences])) if differences else None
        item["sign_p_holm"] = None
        if k and losses:
            effective = [value for value in losses if value != threshold]
            signs[key] = (stats.binomtest(sum(value > threshold for value in effective), len(effective),
                                         alternative="greater").pvalue if effective else 1.0)
        lower, upper = item["simultaneous_low"], item["simultaneous_high"]
        if k == 0:
            category = "baseline"
        elif lower is None:
            category = "insufficient pairs"
        elif upper < 0:
            category = "harm"
        elif lower > threshold:
            category = "meaningful gain"
        elif upper < threshold:
            category = "meaningful gain excluded"
        else:
            category = "inconclusive"
        item["classification"] = category
        summaries.append(item)
    adjusted = holm(signs, family)
    for item in summaries:
        item["sign_p_holm"] = adjusted.get(task_geometry(item))
    return summaries, paired


def diagnostic_table(per_run):
    arms = defaultdict(list)
    for row in per_run:
        if row["task"] == "modular" and row["d"] == 1:
            arms[row["k"], row["init"], row["learning_rate"]].append(row)
    output = []
    for (k, init, rate), group in sorted(arms.items()):
        for row in group:
            reference = next((x for x in arms[k, "gaussian", .003] if x["seed"] == row["seed"]), None)
            output.append({"run_id": row["run_id"], "seed": row["seed"], "k": k,
                           "initialization": init, "rate": rate,
                           "train_accuracy": row["terminal_train_accuracy"],
                           "terminal_loss": row["terminal_test_loss"],
                           "terminal_accuracy": row["terminal_test_accuracy"],
                           "best_loss": row["best_test_loss"], "best_accuracy": row["best_test_accuracy"],
                           "gain_vs_gaussian_main": None if reference is None else
                           reference["terminal_test_loss"] - row["terminal_test_loss"]})
    return output


def compare_attempt1(per_run):
    paths = (Path("results/final_metrics.csv"), Path("results/d5/final_metrics.csv"))
    old = {}
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                old[row["task"], int(row["d"]), int(row["k"]), int(row["seed"])] = row
    compare = []
    for row in per_run:
        key = (*task_geometry(row), row["seed"])
        original = old.get(key)
        if original and row["tranche"] != "diagnostic":
            compare.append({"task": row["task"], "d": row["d"], "k": row["k"], "seed": row["seed"],
                            "attempt1_updates": int(original["steps"]), "attempt2_updates": row["steps"],
                            "attempt1_terminal_loss": float(original["test_loss"]),
                            "attempt2_terminal_loss": row["terminal_test_loss"],
                            "attempt1_terminal_accuracy": float(original["test_accuracy"]),
                            "attempt2_terminal_accuracy": row["terminal_test_accuracy"]})
    return compare


def load_curve(root, run):
    with gzip.open(root / "runs" / run["run_id"] / run["curve"], "rt") as stream:
        return [json.loads(line) for line in stream]


def common_validation_steps(root, runs, attempt1):
    rows = []
    for run in runs:
        d, k, task, seed = (run[key] for key in ("d", "k", "task", "seed"))
        if d not in (5, 32) or run["tranche"] == "diagnostic":
            continue
        folder = "d5" if d == 5 else ("main" if k in (0, 4, 8, 16, 24, 32) else "extension")
        old = attempt1 / folder / "logs" / f"{task}-k{k:02d}-s{seed}.jsonl"
        if not old.is_file():
            continue
        by_step = {row["step"]: row for row in load_curve(root, run)}
        for point in map(json.loads, old.read_text().splitlines()):
            step = point["step"]
            if step in by_step:
                rows.append({"task": task, "d": d, "k": k, "seed": seed, "step": step,
                             "attempt1_validation_loss": point["validation"]["loss"],
                             "attempt2_validation_loss": by_step[step]["validation"]["loss"]})
    return rows


def plot_grid(dims):
    return plt.subplots(len(dims), 2, figsize=(9, 2.18 * len(dims)), squeeze=False)


def facet(axes, dims, xlabel):
    for i, d in enumerate(dims):
        for j, task in enumerate(TASK_NAMES):
            axis = axes[i, j]
            axis.set_title(f"{TASK_NAMES[task]}, d={d}", fontsize=9)
            axis.set_xlabel(xlabel)
            yield axis, d, task


def error_plot(axis, x, y, lo, hi, **options):
    if not len(y):
        return
    error = np.maximum(0, np.stack((np.array(y) - np.array(lo), np.array(hi) - np.array(y))))
    axis.errorbar(x, y, yerr=error, fmt="o", capsize=2, markersize=3, **options)


def finish(fig, path):
    fig.tight_layout(pad=1.2)
    fig.savefig(path)
    plt.close(fig)


def points(rows, d, task):
    return sorted((r for r in rows if r["d"] == d and r["task"] == task), key=lambda r: r["k"])


def study_figures(output, dims, summaries, pairs, per_run, config):
    for xkey, xlabel in (("k", "Periodic coordinates k"), ("k_over_d", "Periodic fraction k/d")):
        for ylabel, metric in (("Terminal test loss (nats)", "terminal_test_loss"),
                               ("Terminal test accuracy", "terminal_test_accuracy")):
            fig, axes = plot_grid(dims)
            for axis, d, task in facet(axes, dims, xlabel):
                all_values = points(summaries, d, task)
                values = [r for r in all_values if r[f"{metric}_ci_low"] is not None]
                if all_values and all_values[0]["k"] == 0:
                    axis.axhline(all_values[0][metric], color=BASE, linestyle="--", linewidth=.7)
                error_plot(axis, [r[xkey] for r in values], [r[metric] for r in values],
                           [r[f"{metric}_ci_low"] for r in values], [r[f"{metric}_ci_high"] for r in values],
                           color=MAIN, linewidth=.7)
                axis.set_ylabel(ylabel)
                if metric.endswith("accuracy"):
                    axis.yaxis.set_major_formatter(PercentFormatter(1))
            finish(fig, output / f"{metric}_by_{xkey}.pdf")

    fig, axes = plot_grid(dims)
    for axis, d, task in facet(axes, dims, "Periodic fraction k/d"):
        values = [p for p in points(summaries, d, task) if p["k"] and p["simultaneous_low"] is not None]
        axis.axhline(0, color=BASE, linewidth=.6)
        axis.axhline(config["practical_gain"], color=HIGHLIGHT, linestyle="--", linewidth=.7)
        x, y = ([r[key] for r in values] for key in ("k_over_d", "gain"))
        for lo, hi, label, color, width in (
            ("simultaneous_low", "simultaneous_high", "Simultaneous 95%", "#a0a9b5", 1.1),
            ("point_low", "point_high", "Pointwise 95%", MAIN, .9),
        ):
            error_plot(axis, x, y, [r[lo] for r in values], [r[hi] for r in values],
                       color=color, linewidth=width, label=label)
        if values and d == dims[0] and task == "modular":
            axis.legend(frameon=False, fontsize=7)
        axis.set_ylabel("Paired loss gain (nats)")
    finish(fig, output / "paired_loss_gain.pdf")

    fig, axes = plot_grid(dims)
    for axis, d, task in facet(axes, dims, "Periodic fraction k/d"):
        values = [p for p in points(summaries, d, task) if p["k"] and p["accuracy_gain_low"] is not None]
        axis.axhline(0, color=BASE, linewidth=.6)
        error_plot(axis, [r["k_over_d"] for r in values], [r["accuracy_gain"] for r in values],
                   [r["accuracy_gain_low"] for r in values], [r["accuracy_gain_high"] for r in values],
                   color=MAIN, linewidth=.8)
        axis.set_ylabel("Paired accuracy gain")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig, output / "paired_accuracy_gain.pdf")

    fig, axes = plt.subplots(2, 1, figsize=(9, 4.7))
    actual = [abs(r["gain"]) for r in summaries if r["gain"] is not None]
    limit = max([.05, *actual])
    max_k = max(dims)
    palette = matplotlib.colormaps["RdBu"].copy()
    palette.set_bad(MISSING)
    for axis, task in zip(axes, TASK_NAMES, strict=True):
        table = np.full((len(dims), max_k + 1), np.nan)
        for i, d in enumerate(dims):
            for row in points(summaries, d, task):
                if row["gain"] is not None:
                    table[i, row["k"]] = row["gain"]
        heat = axis.imshow(table, vmin=-limit, vmax=limit, cmap=palette, aspect="auto", interpolation="nearest")
        fig.colorbar(heat, ax=axis, label="Mean gain (nats)")
        axis.set_yticks(range(len(dims)), dims)
        axis.set_ylabel("Intrinsic dimension d")
        axis.set_title(TASK_NAMES[task])
    axes[-1].set_xlabel("Periodic coordinates k (gray cells lack paired data)")
    finish(fig, output / "gain_heatmap.pdf")

    with PdfPages(output / "endpoint_scatter_and_resources.pdf") as pdf:
        fig, axes = plot_grid(dims)
        for axis, d, task in facet(axes, dims, "Terminal test loss"):
            subset = [r for r in per_run if r["d"] == d and r["task"] == task and r["tranche"] != "diagnostic"]
            xs = [r["terminal_test_loss"] for r in subset]
            ys = [r["best_test_loss"] for r in subset]
            if xs:
                lim = max([.05, *xs, *ys])
                axis.plot([0, lim], [0, lim], color=BASE, linewidth=.6, linestyle="--")
                axis.scatter(xs, ys, c=[r["k"] / d for r in subset], cmap="viridis", vmin=0, vmax=1, s=8)
            axis.set_ylabel("Validation-selected test loss")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plot_grid(dims)
        for axis, d, task in facet(axes, dims, "Periodic fraction k/d"):
            subset = [r for r in pairs if r["d"] == d and r["task"] == task]
            axis.axhline(0, color=BASE, linewidth=.6)
            for seed, group in itertools.groupby(sorted(subset, key=lambda r: r["seed"]), key=lambda r: r["seed"]):
                values = sorted(group, key=lambda r: r["k"])
                axis.plot([r["k"] / d for r in values], [r["terminal_gain"] for r in values],
                          marker=".", linewidth=.45, markersize=3, alpha=.7, label=str(seed))
            axis.set_ylabel("Individual paired gain")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        for label, metric, scale in (
            ("Trainable parameters", "parameter_count", 1),
            ("Estimated training TFLOPs", "flops", 1e12),
            ("Training seconds", "train_seconds", 1),
            ("Mean true-class margin", "terminal_test_margin_mean", 1),
            ("Test logit RMS", "terminal_test_logit_rms", 1),
            ("Classifier weight norm", "terminal_classifier_weight_norm", 1),
            ("Euclidean latent RMS", "terminal_real_latent_rms", 1),
            ("Periodic feature RMS", "terminal_periodic_feature_rms", 1),
            ("Terminal gradient norm", "terminal_gradient_norm_mean", 1),
            ("Shared GPU allocation (MiB)", "gpu_allocated_peak_bytes", 2**20),
        ):
            fig, axes = plot_grid(dims)
            for axis, d, task in facet(axes, dims, "Periodic fraction k/d"):
                values = [r for r in points(summaries, d, task) if r[metric] is not None]
                axis.scatter([r["k_over_d"] for r in values], [r[metric] / scale for r in values], s=9, color=MAIN)
                axis.set_ylabel(label)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def curve_figures(root, output, dims, runs):
    groups = defaultdict(list)
    for run in runs:
        if run["tranche"] != "diagnostic":
            records = [(r["step"], r["flops"], r["train"]["loss"], r["validation"]["loss"])
                       for r in load_curve(root, run)]
            groups[task_geometry(run)].append(np.array(records))
    averaged, trace_rows = {}, []
    for (task, d, k), curves in groups.items():
        data = np.mean(curves, axis=0)
        averaged[task, d, k] = data
        trace_rows.extend({"task": task, "d": d, "k": k, "seeds": len(curves),
                           "step": int(step), "flops": int(flops),
                           "train_loss": train, "validation_loss": validation}
                          for step, flops, train, validation in data)
    write_csv(output / "mean_learning_curves.csv", trace_rows)
    with PdfPages(output / "learning_curves_all_geometries.pdf") as pdf:
        for xkey, xlabel, scale in (("step", "Optimizer updates", 1), ("flops", "Estimated training TFLOPs", 1e12)):
            for d in dims:
                fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), squeeze=False)
                for j, task in enumerate(TASK_NAMES):
                    for i, endpoint in enumerate(("train", "validation")):
                        axis = axes[i, j]
                        for key, trace in sorted(averaged.items(), key=lambda item: item[0][2] in (0, 1, d)):
                            if key[:2] != (task, d):
                                continue
                            k = key[2]
                            x = trace[:, 0 if xkey == "step" else 1] / scale
                            y = trace[:, 2 if endpoint == "train" else 3]
                            color = {0: BASE, 1: MAIN, d: HIGHLIGHT}.get(k, "#b7bec8")
                            axis.plot(x, y, color=color, linewidth=1.05 if k in (0, 1, d) else .55,
                                      label=f"k={k}" if k in (0, 1, d) else None)
                        axis.set_title(f"{TASK_NAMES[task]}, d={d}", fontsize=9)
                        axis.set_xlabel(xlabel)
                        axis.set_ylabel(f"{endpoint.capitalize()} loss (nats)")
                        handles, labels = axis.get_legend_handles_labels()
                        if handles:
                            axis.legend(handles, labels, frameon=False, fontsize=7)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)


def diagnostic_plot(rows, output):
    if not rows:
        return
    arms = defaultdict(list)
    for row in rows:
        arms[row["k"], row["initialization"], row["rate"]].append(row)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), squeeze=False)
    for axis, field, label in zip(axes[0], ("terminal_loss", "terminal_accuracy"),
                                  ("Terminal test loss (nats)", "Terminal test accuracy"), strict=True):
        for i, (arm, values) in enumerate(sorted(arms.items())):
            y = [row[field] for row in values]
            x = np.linspace(i-.10, i+.10, len(y))
            axis.scatter(x, y, s=10, color=MAIN)
            axis.scatter([i], [np.mean(y)], marker="_", s=160, color=HIGHLIGHT)
        axis.set_ylabel(label)
        axis.set_xticks(range(len(arms)), [f"k={k}\n{init}\n{rate:g}" for k, init, rate in sorted(arms)],
                        fontsize=7)
        if field.endswith("accuracy"):
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig, output / "initialization_learning_rate.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tranche", default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempt1-root", type=Path)
    args = parser.parse_args()
    manifest = read_json(args.root / "manifest.json")
    config = manifest["config"]
    evaluation = read_json(args.root / f"evaluation-{args.tranche}.json")
    planned = read_json(args.root / "plan.json")
    per_run = metrics_rows(evaluation["runs"])
    summaries, paired = comparisons(per_run, config["primary_family_size"], config["practical_gain"])
    diagnostic = diagnostic_table(per_run)
    args.output.mkdir(exist_ok=True, parents=True)
    write_csv(args.output / "per_run.csv", per_run)
    write_csv(args.output / "summary.csv", summaries)
    write_csv(args.output / "paired_seeds.csv", paired)
    write_csv(args.output / "initialization_learning_rate.csv", diagnostic)
    write_csv(args.output / "attempt1_terminal_comparison.csv", compare_attempt1(per_run))
    if args.attempt1_root:
        write_csv(args.output / "attempt1_common_validation_steps.csv",
                  common_validation_steps(args.root, evaluation["runs"], args.attempt1_root))
    write_json(args.output / "analysis_status.json", {
        "tranche": args.tranche, "evaluated": len(per_run), "planned": len(planned),
        "intended_for_evaluation": evaluation["planned"], "failures": evaluation["failed"],
        "primary_family_size": config["primary_family_size"], "scope": "reused split, exploratory",
        "classification_counts": {key: sum(r["classification"] == key for r in summaries)
                                  for key in sorted({r["classification"] for r in summaries})},
    })
    plt.rcParams.update({"axes.grid": True, "axes.axisbelow": True, "grid.alpha": .17,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "font.size": 8, "pdf.fonttype": 42})
    dims = [int(d) for d in config["grid"]]
    study_figures(args.output, dims, summaries, paired, per_run, config)
    curve_figures(args.root, args.output, dims, evaluation["runs"])
    diagnostic_plot(diagnostic, args.output)


if __name__ == "__main__":
    main()
