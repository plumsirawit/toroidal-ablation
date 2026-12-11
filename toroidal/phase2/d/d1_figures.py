"""Figures for the D1 report: paired KID gains and sample grids."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#1f1f1f", "#6b6b6b", "#e7e7e7"
ENDPOINTS = {"terminal": ("#257de0", "o", "Terminal (30k updates, primary)"),
             "validation_selected": ("#f47230", "s", "Validation-selected checkpoint")}
CANDIDATES = ["M04", "M08", "T12", "Q12"]
LABELS = {"E12": "R¹²", "M04": "R⁸×T⁴", "M08": "R⁴×T⁸", "T12": "T¹²", "Q12": "SU(2)⁴"}
DATASETS = {"mnist": "MNIST", "fashion-mnist": "Fashion-MNIST"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def gains(results, output):
    rows = list(csv.DictReader((Path(results) / "contrasts.csv").open()))
    threshold = float(rows[0]["threshold"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True, facecolor=SURFACE)
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        _style(ax)
        ax.axvline(0, color=TEXT2, linewidth=1)
        ax.axvline(threshold, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
        ax.text(threshold, len(CANDIDATES) - 0.35, f" δ = {threshold}", color=TEXT2, fontsize=8, va="bottom")
        for offset, (endpoint, (color, marker, _)) in zip((-0.14, 0.14), ENDPOINTS.items()):
            for y, candidate in enumerate(CANDIDATES):
                r = next(r for r in rows if r["endpoint"] == endpoint and r["dataset"] == dataset
                         and r["candidate"] == candidate)
                lo, hi = json.loads(r["simultaneous_95"])
                ax.plot([lo, hi], [y + offset] * 2, color=color, linewidth=2, solid_capstyle="round")
                ax.plot(float(r["mean_gain"]), y + offset, marker=marker, markersize=8, color=color,
                        markeredgecolor=SURFACE, markeredgewidth=2)
        ax.set_yticks(range(len(CANDIDATES)), [f"{LABELS[c]} ({c})" for c in CANDIDATES])
        ax.set_ylim(-0.6, len(CANDIDATES) - 0.2)
        ax.invert_yaxis()
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("KID gain over R¹² (E12 − candidate; positive = better)", color=TEXT2, fontsize=9)
    handles = [plt.Line2D([], [], color=c, marker=m, markersize=8, linewidth=2, label=l)
               for c, m, l in ENDPOINTS.values()]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.text(0.01, 0.01, "Mean paired gain over 8 seeds; bars are Bonferroni-simultaneous 95% intervals "
             "(family of 8 per endpoint).", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(output, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def grids(root, output, seed=0):
    root = Path(root)
    fig, axes = plt.subplots(2, 5, figsize=(12.5, 5.6), facecolor=SURFACE)
    for row, dataset in zip(axes, DATASETS):
        for ax, geometry in zip(row, LABELS):
            images = torch.load(root / "evaluation" / f"{dataset}-{geometry}-s{seed}-grid.pt",
                                weights_only=False)["images"][:36].float() / 255
            tiles = images.reshape(6, 6, 28, 28).permute(0, 2, 1, 3).reshape(168, 168)
            ax.imshow(tiles.numpy(), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f"{DATASETS[dataset]} · {LABELS[geometry]}", color=TEXT, fontsize=9)
    fig.text(0.01, 0.01, f"Uncurated test-time samples, seed {seed}, terminal checkpoint, 128 NFE.",
             color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output, dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    root, results = sys.argv[1], Path(sys.argv[2])
    gains(results, results / "kid-gains.png")
    grids(root, results / "samples-seed0.png")
