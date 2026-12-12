"""Compact run and checkpoint inventory for a partial validation tranche."""
import csv
from pathlib import Path

from .study import atomic, read_json, write_json
from .train import cost_proxy


def csv_rows(path, rows):
    if not rows:
        return
    with atomic(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_progress(output, manifest, destination):
    destination = Path(destination)
    rows, checkpoints, curves = [], {}, []
    for spec in manifest["runs"]:
        directory = output / "runs" / spec["id"]
        complete = directory / "complete.json"
        index_file = directory / "checkpoint-index.json"
        learning_file = directory / "learning.json"
        error = directory / "error.json"
        row = dict(spec, state="not_started", step=0, validation_loss=None,
                   validation_joint=None, train_joint=None, best_step=None,
                   best_validation_loss=None, train_seconds=None, max_rss_kib=None,
                   error=None, **cost_proxy(spec))
        if index_file.exists():
            index = read_json(index_file)
            checkpoints[spec["id"]] = index
            row.update(state="partial", step=index["latest"])
        if learning_file.exists():
            for logged in read_json(learning_file):
                curves.append(dict(id=spec["id"], step=logged["step"], examples=logged["examples"],
                                   train_seconds=logged["train_seconds"], eval_seconds=logged["eval_seconds"],
                                   full_train=logged["full_train"], train_loss=logged["train"]["loss"],
                                   train_joint=logged["train"]["joint"], validation_loss=logged["validation"]["loss"],
                                   validation_joint=logged["validation"]["joint"]))
        if complete.exists():
            metrics = read_json(complete)
            terminal, selected = metrics["terminal"], metrics["selected"]
            row.update(state="complete_validation_only", step=terminal["step"],
                       validation_loss=terminal["validation"]["loss"], validation_joint=terminal["validation"]["joint"],
                       train_joint=terminal["train"]["joint"], best_step=selected["step"],
                       best_validation_loss=selected["validation"]["loss"],
                       train_seconds=terminal["train_seconds"], max_rss_kib=metrics["max_rss_kib"])
        elif error.exists():
            row.update(state="failed", error=read_json(error)["error"])
        rows.append(row)
    csv_rows(destination / "per_run.csv", rows)
    csv_rows(destination / "learning_curves.csv", curves)
    write_json(destination / "checkpoint-index.json", checkpoints)
    return rows
