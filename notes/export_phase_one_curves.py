"""Export the training and validation curves shown in the Phase I report."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def export_curves(run_root: Path, destination: Path) -> None:
    with destination.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("dimension", "task", "task_id", "k", "step", "gflops", "train", "validation"))
        for stage, comparison, interval in (("main", 8, 200), ("d5", 1, 1000)):
            folder = run_root / stage
            config = json.loads((folder / "manifest.json").read_text())["config"]
            for task_id, task in enumerate(config["tasks"]):
                for k in (0, comparison):
                    trajectories = []
                    for seed in config["seeds"]:
                        log = folder / "logs" / f"{task}-k{k:02d}-s{seed}.jsonl"
                        trajectories.append([json.loads(line) for line in log.read_text().splitlines()])
                    for index, records in enumerate(zip(*trajectories, strict=True)):
                        step, flops = records[0]["step"], records[0]["training_flops"]
                        if any((row["step"], row["training_flops"]) != (step, flops) for row in records):
                            raise ValueError(f"Seed trajectories disagree on logging points for {task}, k={k}")
                        if step % interval and index != len(trajectories[0]) - 1:
                            continue
                        train, validation = (mean(row[split]["loss"] for row in records)
                                             for split in ("train", "validation"))
                        writer.writerow((config["d"], task, task_id, k, step, f"{flops / 1e9:.8f}",
                                         f"{train:.8f}", f"{validation:.8f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("phase_one_learning_curves.csv"))
    args = parser.parse_args()
    export_curves(args.run_root, args.output)
