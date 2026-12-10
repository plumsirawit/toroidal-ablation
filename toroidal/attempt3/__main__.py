"""Plan, pilot, freeze, train and evaluate the Attempt 3 study."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from itertools import groupby
from pathlib import Path
import sys
import time

import torch

from toroidal.attempt2.train import runtime
from toroidal.data import examples, split_digest
from .protocol import (CONFIG, batch_digest, batch_indices, code_commit, config_split,
                       create_model, degree_digest, degree_stream, diagnostic_split, digest,
                       environment, now, plan, read_json, source, write_json)
from .runner import resume_point, run_group, test_checkpoint


def make_manifest(config, execution, device, runs, split, pilot):
    batches = {str(seed): batch_digest(batch_indices(len(split["train"]), config["batch_size"],
                                                    config["stopping"]["steps"], seed))
               for seed in config["seeds"]}
    draws = {str(seed): degree_digest(degree_stream(seed, config["stopping"]["steps"],
                                                   config["search"]["seed_offset"]))
             for seed in config["seeds"]}
    body = {"schema": 1, "config": config, "execution": execution, "code_commit": code_commit(),
            "sources": source(), "batch_hashes": batches, "degree_hashes": draws,
            "split_hash": split_digest(split), "plan_hash": digest(json.dumps(runs, sort_keys=True).encode()),
            "environment": environment(device), "pilot": pilot, "frozen_at_utc": now()}
    return {**body, "freeze_id": digest(json.dumps(body, sort_keys=True).encode())}


def publish(root, manifest, runs, split, probes):
    if (root / "manifest.json").exists():
        raise FileExistsError("Use a new directory to freeze a study")
    for name, value in (("plan.json", runs), ("split.json", split), ("probe_ids.json", probes), ("manifest.json", manifest)):
        write_json(root / name, value)


def load_frozen(root):
    manifest = read_json(root / "manifest.json")
    contents = {key: value for key, value in manifest.items() if key != "freeze_id"}
    if digest(json.dumps(contents, sort_keys=True).encode()) != manifest["freeze_id"]:
        raise ValueError("Frozen manifest changed")
    runs, split = (read_json(root / name) for name in ("plan.json", "split.json"))
    if (source() != manifest["sources"] or split_digest(split) != manifest["split_hash"]
            or digest(json.dumps(runs, sort_keys=True).encode()) != manifest["plan_hash"]):
        raise ValueError("Source, split or plan differs from the frozen manifest")
    probes = read_json(root / "probe_ids.json")
    if probes != diagnostic_split(split, manifest["config"]):
        raise ValueError("Latent probe sample differs from the frozen protocol")
    return manifest, runs, split, probes


def describe_runs(root, runs):
    rows = []
    for spec in runs:
        directory = root / "runs" / spec["run_id"]
        attempts = sorted(directory.glob("attempt-*/status.json"))
        last = read_json(attempts[-1]) if attempts else {}
        state = "trained" if (directory / "trained.json").is_file() else last.get("state", "planned")
        rows.append({"run_id": spec["run_id"], "state": state, "attempts": len(attempts), "last": last})
    return rows


def train(root, manifest, runs, split, probes, device, retry):
    config, execution = manifest["config"], manifest["execution"]
    groups = defaultdict(list)
    states = describe_runs(root, runs)
    for spec, state in zip(runs, states, strict=True):
        if state["state"] == "trained" or (state["state"] == "failed" and not retry):
            continue
        resume = resume_point(root / "runs" / spec["run_id"])
        groups[spec["arm"], spec["task"], resume[1]["step"] if resume else -1].append(spec)
    fit_split = {key: split[key] for key in ("train", "validation")}
    for group in groups.values():
        first = group[0]
        mode = execution["search_engine"] if first["learned"] else execution["fixed_engine"]
        parallel = execution["fixed_group"] if mode == "graph" and not first["learned"] else 1
        for index in range(0, len(group), parallel):
            current = group[index:index+parallel]
            start = time.perf_counter()
            run_group(root / "runs", current, config, fit_split, probes, device, mode, manifest)
            print(f"{first['arm']} {first['task']} group of {len(current)} resolved in "
                  f"{time.perf_counter() - start:.1f}s", flush=True)
    write_json(root / "status.json", describe_runs(root, runs))


def evaluate_all(root, manifest, runs, split, device):
    status = describe_runs(root, runs)
    unresolved = [row for row in status if row["state"] not in ("trained", "failed")]
    if unresolved:
        raise RuntimeError(f"{len(unresolved)} planned runs still unresolved; held-out evaluation blocked")
    result_path = root / "evaluation.json"
    if result_path.exists():
        print("Using existing frozen evaluation", flush=True)
        return
    config = manifest["config"]
    data = {task: examples(split["test"], task, device) for task in config["tasks"]}
    complete, failures = [], []
    for spec, state in zip(runs, status, strict=True):
        if state["state"] == "failed":
            failures.append(state)
            continue
        folder = root / "runs" / spec["run_id"]
        record = read_json(folder / "trained.json")
        terminal = test_checkpoint(folder / record["terminal_path"], spec, config, data[spec["task"]], device)
        best = terminal if record["best_path"] == record["terminal_path"] else test_checkpoint(
            folder / record["best_path"], spec, config, data[spec["task"]], device)
        complete.append({**record, "test": {"terminal": terminal, "best": best}})
    write_json(result_path, {"freeze_id": manifest["freeze_id"], "planned": len(runs), "evaluated_at": now(),
                             "failures": failures, "runs": complete})
    print(f"Held-out endpoints evaluated for {len(complete)} of {len(runs)} scheduled runs", flush=True)


def smoke(root, config, args, device):
    config = {**config, "stopping": {"mode": "updates", "steps": args.pilot_steps},
              "seeds": config["seeds"][:args.fixed_group],
              "milestones": [0, 1000, args.pilot_steps]}
    config["milestones"] = sorted({value for value in config["milestones"] if value <= args.pilot_steps})
    runs = [spec for spec in plan(config) if
            (spec["task"] == "modular" and spec["arm"] in ("E00", "F01", "F05", "F06", "F09", "S00"))
            or (spec["arm"] == "S00" and spec["task"] == "integer")]
    runs = [spec for spec in runs
            if spec["arm"] in ("F01", "F09") or spec["seed"] == config["seeds"][0]]
    split = config_split(config)
    execution = {"device": str(device), "fixed_engine": args.fixed_engine, "fixed_group": args.fixed_group,
                 "search_engine": args.search_engine}
    probes = diagnostic_split(split, config)
    # The pilot folder intentionally has no test partition or held-out evaluator.
    manifest = make_manifest(config, execution, device, runs, split, [])
    train(root, manifest, runs, split, probes, device, retry=False)
    measured = []
    for spec in runs:
        row = read_json(root / "runs" / spec["run_id"] / "trained.json")
        measured.append({"run_id": spec["run_id"], "arm": spec["arm"], "task": spec["task"],
                         "steps": row["terminal"]["step"], "training_seconds": row["terminal"]["training_seconds"],
                         "elapsed_seconds": row["end_to_end_seconds"],
                         "gpu_allocated_peak_bytes": row["terminal"].get("gpu_allocated_peak_bytes"),
                         "gpu_reserved_peak_bytes": row["terminal"].get("gpu_reserved_peak_bytes"),
                         "conditional_alternatives": row["terminal"]["conditional_alternatives"],
                         "degree_updates": row["terminal"]["degree_updates"]})
    write_json(root / "pilot.json", {"execution": execution, "environment": manifest["environment"],
                                   "argv": [sys.executable, "-m", "toroidal.attempt3", *sys.argv[1:]],
                                   "runs": measured})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "pilot", "freeze", "train", "status", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fixed-engine", choices=("eager", "graph"), default="eager")
    parser.add_argument("--search-engine", choices=("eager", "graph"), default="eager")
    parser.add_argument("--fixed-group", type=int, default=1)
    parser.add_argument("--pilot-steps", type=int, default=1200)
    parser.add_argument("--execution-record", type=Path)
    parser.add_argument("--pilot-report", type=Path, action="append", default=[])
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.action == "status":
        plans = read_json(root / "plan.json")
        for arm, states in groupby(
            zip(plans, describe_runs(root, plans), strict=True),
            key=lambda item: item[0]["arm"],
        ):
            print(arm, dict(Counter(row["state"] for _, row in states)))
        return
    if args.action == "plan":
        root.mkdir(parents=True, exist_ok=True)
        if (root / "manifest.json").exists():
            raise FileExistsError("Use a separate directory for drafting a plan")
        write_json(root / "plan.json", plan(read_json(args.config)))
        return

    device = torch.device(args.device)
    runtime(device)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "pilot":
            smoke(root, read_json(args.config), args, device)
        elif args.action == "freeze":
            if not args.execution_record or not args.pilot_report:
                raise ValueError("Record the execution mode, tests and hardware pilot before freezing")
            config = read_json(args.config)
            execution = read_json(args.execution_record)
            if execution["device"] != args.device:
                raise ValueError("Execution device differs from the requested freeze device")
            runs, split = plan(config), config_split(config)
            if len(runs) != 256 or len({s["run_id"] for s in runs}) != 256:
                raise ValueError("Main freeze requires the complete 256-run plan")
            for spec in runs:
                create_model(spec)
            manifest = make_manifest(config, execution, device, runs, split,
                                     [read_json(path) for path in args.pilot_report])
            publish(root, manifest, runs, split, diagnostic_split(split, config))
        else:
            manifest, runs, split, probes = load_frozen(root)
            if manifest["execution"]["device"] != args.device or manifest["environment"]["torch"] != str(torch.__version__):
                raise ValueError("Use the frozen device and PyTorch build")
            with (root / "commands.jsonl").open("a") as stream:
                stream.write(json.dumps({"at": now(), "argv": [sys.executable, "-m", "toroidal.attempt3", *sys.argv[1:]]}) + "\n")
            if args.action == "train":
                train(root, manifest, runs, split, probes, device, args.retry_failed)
            else:
                evaluate_all(root, manifest, runs, split, device)


if __name__ == "__main__":
    main()
