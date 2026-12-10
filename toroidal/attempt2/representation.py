"""Periodic character and Euclidean Fourier diagnostics of saved checkpoints."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy import fft, stats
import torch

from toroidal.data import examples
from toroidal.model import periodic_features
from .analyze import write_csv
from .protocol import read_json
from .train import load_checkpoint


def wrapped(x):
    return (x + .5) % 1 - .5


def phase_coherence(phases, permutations, rng):
    theta = np.exp(np.complex64(2j * np.pi) * phases.astype(np.float32))
    spectrum = abs(fft.fft(theta, axis=0) / len(theta))
    null = []
    for count in itertools.batched(range(permutations), 16):
        order = np.stack([rng.permutation(len(theta)) for _ in count])
        rotated = abs(fft.fft(theta[order], axis=1)[:, 1:] / len(theta))
        null.extend(rotated.max(axis=(1, 2)))
    null = np.asarray(null)
    indices = spectrum[1:].argmax(axis=0) + 1
    peaks = spectrum[indices, np.arange(len(indices))]
    p = (1 + np.sum(null[:, None] >= peaks[None, :], axis=0)) / (1 + len(null))
    return spectrum, indices, peaks, null, p


def real_power(values):
    centered = values.astype(np.float64)
    centered -= centered.mean(axis=0)
    power = abs(fft.rfft(centered, axis=0)[1:]) ** 2
    zero = np.ptp(values, axis=0) == 0
    norms = power.sum(axis=0)
    np.divide(power, norms, out=power, where=~zero)
    power[:, zero] = 0
    peak = power.argmax(axis=0) + 1
    peak[zero] = 0
    return power, peak, zero


def selected_checkpoint_steps(row, config):
    steps = {0, row["steps"], row["best_validation_step"]}
    steps.update(set(config["spectra"]["progress_steps"]) & set(config["milestones"]))
    return sorted(steps)


def spectrum_job(job):
    root, out, row, config = job
    torch.set_num_threads(1)
    run_id = row["run_id"]
    folder = root / "runs" / run_id / row["attempt"] / "checkpoints"
    out.mkdir(exist_ok=True, parents=True)
    d, k = row["d"], row["k"]
    output = []
    for step in selected_checkpoint_steps(row, config):
        name = f"{run_id}-step{step:05d}.npz"
        checkpoint = torch.load(folder / f"{step:05d}.pt", map_location="cpu", weights_only=True)
        arrays = {}
        spectral = []
        for table in ("encoder_a", "encoder_b"):
            state = checkpoint[f"{table}.weight"].numpy()
            record = {"run_id": run_id, "task": row["task"], "d": d, "k": k, "seed": row["seed"],
                      "initialization": row["init"], "rate": row["learning_rate"],
                      "step": step, "table": table, "artifact": name,
                      "terminal_test_loss": row["test"]["terminal"]["loss"],
                      "terminal_test_accuracy": row["test"]["terminal"]["accuracy"],
                      "max_nonzero_coherence": None, "peak_coordinate": None,
                      "peak_frequency": None, "coordinate_zero_frequency": None, "table_adjusted_p": None,
                      "max_same_coordinate_shared_frequency": None,
                      "dominant_real_frequency": None, "zero_variance_real_coordinates": None}
            if k:
                key = f"{run_id}:{step}:{table}:{config['spectra']['seed']}"
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))
                coherence, frequency, peaks, null, p = phase_coherence(
                    state[:, -k:], config["spectra"]["permutations"], rng)
                c = int(peaks.argmax())
                arrays.update({f"{table}_coherence": coherence, f"{table}_frequency": frequency,
                               f"{table}_maxima": peaks, f"{table}_null": null, f"{table}_adjusted_p": p})
                record.update(max_nonzero_coherence=float(peaks[c]), peak_coordinate=c,
                              peak_frequency=int(frequency[c]), coordinate_zero_frequency=float(coherence[0, c]),
                              table_adjusted_p=float(p[c]))
                spectral.append(coherence)
            if d > k:
                power, peaks, zero = real_power(state[:, :d-k])
                arrays.update({f"{table}_real_power": power, f"{table}_real_frequency": peaks,
                               f"{table}_zero_variance": zero})
                record.update(dominant_real_frequency=int(power.sum(axis=1).argmax()) + 1
                              if not zero.all() else None, zero_variance_real_coordinates=int(zero.sum()))
            output.append(record)
        if k:
            agreement = float(np.minimum(spectral[0][1:], spectral[1][1:]).max())
            output[-2]["max_same_coordinate_shared_frequency"] = agreement
            output[-1]["max_same_coordinate_shared_frequency"] = agreement
        np.savez_compressed(out / name, **arrays)
    return output


def plots(root, results, output, config, split):
    arms = defaultdict(list)
    for row in results:
        if row["d"] <= 3:
            key = (row["d"], row["k"], row["task"], row["init"], row["learning_rate"])
            arms[key].append(row)
    latent = []
    with PdfPages(output / "small_dimension_embeddings.pdf") as pdf:
        for (d, k, task, init, rate), group in sorted(arms.items()):
            ordered = sorted(group, key=lambda r: (r["best"]["validation"]["loss"], r["seed"]))
            positions = dict.fromkeys((0, len(ordered)//2, len(ordered)-1))
            for rank in positions:
                row = ordered[rank]
                folder = root / "runs" / row["run_id"] / row["attempt"] / "checkpoints"
                fig, axes = plt.subplots(d, 2, figsize=(9, 2.0*d+1.2), squeeze=False)
                # The order and choice of seeds use validation only.
                color = {0: "#86909d", 5000: "#245b91", 20000: "#1c7968", row["steps"]: "#af5227"}
                for step in sorted(set(color) & set(selected_checkpoint_steps(row, config))):
                    state = torch.load(folder / f"{step:05d}.pt", map_location="cpu", weights_only=True)
                    for column, table in enumerate(("encoder_a", "encoder_b")):
                        array = state[f"{table}.weight"].numpy()
                        for i, axis in enumerate(axes[:, column]):
                            y = wrapped(array[:, i]) if i >= d-k else array[:, i]
                            axis.scatter(np.arange(97), y, s=5, alpha=.55, color=color[step], label=str(step))
                            if i >= d-k:
                                axis.set_ylim(-.52, .52)
                                axis.axhline(.5, linestyle=":", linewidth=.55, color="#444")
                                axis.axhline(-.5, linestyle=":", linewidth=.55, color="#444")
                            if column == 0:
                                axis.set_ylabel(f"Coord. {i+1} " + ("(turns)" if i >= d-k else "(real)"))
                            if i == 0:
                                axis.set_title(f"Operand {['A', 'B'][column]}", fontsize=9)
                            if i == d-1:
                                axis.set_xlabel("Token ID")
                axes[0, -1].legend(title="Update", frameon=False, fontsize=7, loc="upper right")
                fig.suptitle(f"{task}, d={d}, k={k}, {init}, LR {rate:g}, seed {row['seed']} "
                             f"(validation rank {rank+1}/{len(ordered)})", fontsize=10)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
                if task == "modular":
                    latent.append(latent_comparison(root, row, config, split))
    write_csv(output / "selected_latent_and_classifier.csv", latent)


@torch.inference_mode()
def latent_comparison(root, row, config, split):
    path = root / "runs" / row["run_id"] / row["terminal_checkpoint"]
    cpu = torch.device("cpu")
    model = load_checkpoint(path, row, config, cpu)
    pairs, labels = examples(split["validation"], row["task"], cpu)
    targets = labels.numpy()
    rng = np.random.default_rng(6017)
    cohorts = {label: np.flatnonzero(targets == label) for label in np.unique(targets)}
    eligible = [i for i, target in enumerate(targets) if len(cohorts[target]) > 1]
    anchors = rng.choice(eligible, size=1024)
    equivalents = np.array([rng.choice(cohorts[targets[i]][cohorts[targets[i]] != i]) for i in anchors])
    random = rng.integers(len(pairs), size=len(anchors))
    z = model.encoder_a(pairs[:, 0]) + model.encoder_b(pairs[:, 1])
    k = row["k"]

    def distance(state, right):
        delta = state[anchors] - state[right]
        if k:
            delta[:, -k:] = wrapped(delta[:, -k:])
        return float(np.linalg.norm(delta, axis=1).mean())

    before_equal = distance(z.numpy(), equivalents)
    before_random = distance(z.numpy(), random)
    for block in model.blocks:
        z = block(z)
    logits = model.decoder(periodic_features(z, k))
    return {"run_id": row["run_id"], "before_same_sum_distance": before_equal,
            "before_random_distance": before_random,
            "after_same_sum_distance": distance(z.numpy(), equivalents),
            "after_random_distance": distance(z.numpy(), random),
            "unique_validation_predictions": logits.argmax(dim=1).unique().numel(),
            "classifier_weight_norm": model.decoder.weight.norm().item()}


def correlations(rows, output):
    groups = defaultdict(list)
    for row in rows:
        if row["step"] == 30000 and row["max_nonzero_coherence"] is not None:
            groups[(row["task"], row["d"], row["k"], row["initialization"], row["rate"], row["table"])].append(row)
    comparisons = []
    for key, group in sorted(groups.items()):
        if len(group) < 3:
            continue
        a = [r["max_nonzero_coherence"] for r in group]
        correlation = {"task": key[0], "d": key[1], "k": key[2], "init": key[3],
                       "rate": key[4], "table": key[5], "n": len(group)}
        for field in ("terminal_test_accuracy", "terminal_test_loss"):
            b = [r[field] for r in group]
            correlation[field] = float(stats.spearmanr(a, b).statistic) if len(set(a)) > 1 and len(set(b)) > 1 else None
        comparisons.append(correlation)
    write_csv(output / "coherence_performance_spearman.csv", comparisons)
    with PdfPages(output / "coherence_and_performance.pdf") as pdf:
        for task in ("modular", "integer"):
            subset = [r for r in rows if r["task"] == task and r["step"] == 30000
                      and r["max_nonzero_coherence"] is not None]
            if not subset:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5))
            for axis, metric in zip(axes, ("terminal_test_loss", "terminal_test_accuracy"), strict=True):
                artist = axis.scatter([r["max_nonzero_coherence"] for r in subset], [r[metric] for r in subset],
                                      c=[r["d"] for r in subset], cmap="viridis", alpha=.68, s=8)
                axis.set_xlabel("Maximum nonzero character coherence")
                axis.set_ylabel(metric.replace("_", " "))
                fig.colorbar(artist, ax=axis, label="Intrinsic dimension d")
            fig.suptitle(task.title())
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tranche", default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = read_json(args.root / "manifest.json")["config"]
    evaluation = read_json(args.root / f"evaluation-{args.tranche}.json")
    args.output.mkdir(parents=True, exist_ok=True)
    output = []
    jobs = [(args.root, args.output / "spectra", row, config) for row in evaluation["runs"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(spectrum_job, jobs, chunksize=8):
            output.extend(result)
    write_csv(args.output / "embedding_spectra_index.csv", output)
    correlations(output, args.output)
    plots(args.root, evaluation["runs"], args.output, config, read_json(args.root / "split.json"))


if __name__ == "__main__":
    main()
