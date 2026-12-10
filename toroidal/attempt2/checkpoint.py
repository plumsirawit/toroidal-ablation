"""Durable model/Adam pairs, restart metadata, and a portable checkpoint index."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

import torch

from .protocol import read_json, write_json


WEIGHT_NAME = re.compile(r"([0-9]+)\.pt\Z")


def adam_path(weights):
    return weights.with_suffix(".adam.pt")


def copy_tensors(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: copy_tensors(item) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_tensors(item) for item in value]
    if isinstance(value, tuple):
        return tuple(copy_tensors(item) for item in value)
    return value


def snapshot(model, optimizer):
    return copy_tensors(model.state_dict()), copy_tensors(optimizer.state_dict())


def save_atomic(value, destination):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(destination)


def save_pair(directory, step, state):
    weights = directory / f"{step:05d}.pt"
    model, adam = state
    save_atomic(model, weights)
    save_atomic(adam, adam_path(weights))
    return weights


def load_pair(weights):
    return (torch.load(weights, map_location="cpu", weights_only=True),
            torch.load(adam_path(weights), map_location="cpu", weights_only=True))


def tree_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prior_resume_point(directory):
    for path in sorted(directory.glob("attempt-*/resume-point.json"), reverse=True):
        pointer = read_json(path)
        weights = path.parent / "checkpoints" / f"{pointer['step']:05d}.pt"
        best = path.parent / "checkpoints" / f"{pointer['best_step']:05d}.pt"
        if all(file.is_file() for file in (weights, adam_path(weights), best, adam_path(best))):
            return path.parent, pointer
    return None


def restore_prefix(old_attempt, pointer, new_attempt):
    """Carry a committed prefix into a new attempt without copying tensor storage."""
    with gzip.open(old_attempt / "curve.jsonl.gz", "rt") as source:
        history = []
        for line in source:
            row = json.loads(line)
            if row["step"] > pointer["step"]:
                break
            history.append(row)
            if row["step"] == pointer["step"]:
                break
    if not history or history[-1]["step"] != pointer["step"]:
        raise ValueError("Resume-point update has no corresponding metric record")
    best = min(history, key=lambda row: row["validation"]["loss"])
    if best["step"] != pointer["best_step"]:
        raise ValueError("Resume-point validation selection does not match curve prefix")
    for weights in sorted((old_attempt / "checkpoints").glob("*.pt")):
        match = WEIGHT_NAME.fullmatch(weights.name)
        if match and int(match.group(1)) <= pointer["step"] and adam_path(weights).is_file():
            folder = new_attempt / "checkpoints"
            (folder / weights.name).hardlink_to(weights)
            (folder / adam_path(weights).name).hardlink_to(adam_path(weights))
    with gzip.open(new_attempt / "curve.jsonl.gz", "wt", compresslevel=3) as destination:
        destination.writelines(json.dumps(row, allow_nan=False) + "\n" for row in history)
    return history[-1], best


def verify_optimizer(path, step):
    state = torch.load(path, map_location="cpu", weights_only=True)
    moments = state["state"]
    if step:
        count = sum(len(group["params"]) for group in state["param_groups"])
        if len(moments) != count or any(
            int(value["step"].item()) != step or not {"exp_avg", "exp_avg_sq"} <= value.keys()
            for value in moments.values()
        ):
            raise ValueError(f"Incomplete Adam state at {path}")
    elif moments:
        raise ValueError(f"Initialization unexpectedly has Adam moment buffers at {path}")
    return len(moments)


def create_index(root, destination, verify=False):
    manifest = read_json(root / "manifest.json")
    specs = read_json(root / "plan.json")
    columns = ("run_id", "tranche", "task", "d", "k", "seed", "initializer", "learning_rate",
               "attempt", "status", "step", "roles", "weights_path", "weight_bytes", "weight_sha256",
               "adam_path", "adam_bytes", "adam_sha256", "adam_state", "adam_parameter_states",
               "batch_digest", "next_batch_index", "source_commit", "curve_path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    counts = {"weights": 0, "with_adam": 0, "legacy_weights_only": 0,
              "trained_runs": 0, "trained_with_complete_adam": 0}
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        for spec in specs:
            run_id = spec["run_id"]
            run = root / "runs" / run_id
            result_path = run / "trained.json"
            result = read_json(result_path) if result_path.is_file() else None
            counts["trained_runs"] += int(result is not None)
            chosen = {}
            for attempt in sorted(run.glob("attempt-*")):
                state_file = attempt / "status.json"
                state = read_json(state_file) if state_file.is_file() else {}
                for weights in sorted((attempt / "checkpoints").glob("*.pt")):
                    match = WEIGHT_NAME.fullmatch(weights.name)
                    if not match:
                        continue
                    step = int(match.group(1))
                    adam = adam_path(weights)
                    paired = adam.is_file()
                    roles = []
                    if step == 0:
                        roles.append("initialization")
                    if step in manifest["config"]["milestones"]:
                        roles.append("milestone")
                    final_attempt = result and result["attempt"] == attempt.name
                    if final_attempt and step == spec["steps"]:
                        roles.append("terminal")
                    if final_attempt and step == result["best_validation_step"]:
                        roles.append("validation_selected")
                    if final_attempt:
                        chosen[step] = paired
                    counts["weights"] += 1
                    counts["with_adam" if paired else "legacy_weights_only"] += 1
                    writer.writerow({
                        "run_id": run_id, "tranche": spec["tranche"], "task": spec["task"],
                        "d": spec["d"], "k": spec["k"], "seed": spec["seed"], "initializer": spec["init"],
                        "learning_rate": spec["learning_rate"], "attempt": attempt.name,
                        "status": state.get("state", "unknown"), "step": step,
                        "roles": ";".join(roles or ["archived"]),
                        "weights_path": str(weights.relative_to(root)), "weight_bytes": weights.stat().st_size,
                        "weight_sha256": tree_digest(weights) if verify else None,
                        "adam_path": str(adam.relative_to(root)) if paired else None,
                        "adam_bytes": adam.stat().st_size if paired else None,
                        "adam_sha256": tree_digest(adam) if verify and paired else None,
                        "adam_state": "stored" if paired else ("empty_at_initialization" if step == 0 else "not_recorded"),
                        "adam_parameter_states": verify_optimizer(adam, step) if verify and paired else None,
                        "batch_digest": manifest["batch_hashes"][str(spec["seed"])],
                        "next_batch_index": step, "source_commit": state.get("source_commit", manifest["code_commit"]),
                        "curve_path": str((attempt / "curve.jsonl.gz").relative_to(root)),
                    })
            if result:
                required = {0, spec["steps"], result["best_validation_step"], *manifest["config"]["milestones"]}
                if required - chosen.keys():
                    raise ValueError(f"{run_id} is missing required weights at steps {sorted(required - chosen.keys())}")
                if result.get("terminal_optimizer") and not all(chosen.values()):
                    raise ValueError(f"{run_id} is missing required Adam states")
                if all(chosen.values()):
                    counts["trained_with_complete_adam"] += 1
    temporary.replace(destination)
    write_json(destination.with_suffix(".json"), {"root": str(root), **counts})
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify", action="store_true", help="SHA-256 and validate every saved Adam state")
    args = parser.parse_args()
    print(json.dumps(create_index(args.root, args.output, args.verify), indent=2))


if __name__ == "__main__":
    main()
