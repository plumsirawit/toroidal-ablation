"""Plan, pilot, freeze, train, and evaluate Phase I Attempt 2."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
from collections import defaultdict
import multiprocessing
from pathlib import Path
import sys
import time

import torch

from toroidal.data import examples
from toroidal.run import hardware
from .checkpoint import prior_resume_point
from .metrics import evaluate
from .protocol import (DEFAULT_CONFIG, config_split, diagnostic_split, freeze,
                       frozen_inputs, plan, read_json, register_checkpoint_source, specification, write_json)
from .train import load_checkpoint, runtime, train_group, train_run, utc_now


def progress(spec, record):
    print(f"{spec['run_id']} step={record['step']} wall={record['wall_seconds']:.2f}s", flush=True)


def jobspec_matches(spec, tranche):
    return tranche == "all" or spec["tranche"] == tranche


def train_job(job):
    root, specs, config, split, probe, device, mode, fingerprints, source_commit = job
    runtime(device)
    result = train_group(root, specs, config, split, probe, device, mode, fingerprints, progress, source_commit)
    return f"{len(result)}/{len(specs)} trained", specs[0]["run_id"]


def pilot(root, config, device, mode, steps):
    config = {**config, "stopping": {"mode": "updates", "steps": steps},
              "milestones": [steps], "log_every": 200}
    split = config_split(config)
    probe = diagnostic_split(split, config)
    training = {label: split[label] for label in ("train", "validation")}
    results = []
    for d in (1, 5, 32, 100):
        for k in (0, d):
            # Both class counts appear, including the largest model at d=100.
            task = "integer" if d in (5, 100) else "modular"
            spec = specification(config, d, k, task, 52, "pilot")
            if mode == "streams":
                specs = [specification(config, d, k, task, seed, "pilot") for seed in config["seeds"]]
                saved = train_group(root / "runs", specs, config, training, probe, device, mode, {}, progress)
                if len(saved) != len(specs):
                    raise RuntimeError("Pilot failed to train every seed")
                result = saved[0]
            else:
                result = train_run(root / "runs", spec, config, training, probe, device, mode,
                                   on_progress=progress)
            terminal = result["terminal"]
            group_size = terminal["execution_group_size"]
            results.append({
                **spec, "training_seconds": terminal["training_seconds"],
                "wall_seconds": result["end_to_end_seconds"],
                "execution_group_size": group_size,
                "group_wall_seconds": max(r["end_to_end_seconds"] for r in saved) if mode == "streams"
                else result["end_to_end_seconds"],
                "updates_per_training_second": group_size * steps / terminal["training_seconds"],
                "gpu_allocated_peak_bytes": terminal.get("gpu_allocated_peak_bytes"),
                "gpu_reserved_peak_bytes": terminal.get("gpu_reserved_peak_bytes"),
                "gradient_flags_terminal": terminal["gradient_norm"]["nonfinite"],
            })
    write_json(root / "pilot.json", {"command": [sys.executable, "-m", "toroidal.attempt2", *sys.argv[1:]],
                                    "device": hardware(device), "engine": mode, "runs": results})


def status_rows(root, specs):
    records = []
    for spec in specs:
        directory = root / "runs" / spec["run_id"]
        attempts = sorted(directory.glob("attempt-*/status.json"))
        last = read_json(attempts[-1]) if attempts else {}
        complete = (directory / "trained.json").is_file()
        records.append({**spec, "state": "trained" if complete else last.get("state", "planned"),
                        "attempts": len(attempts), "last_attempt": last or None})
    return records


def run_train(root, manifest, specs, split, probe, args):
    config = manifest["config"]
    training = {label: split[label] for label in ("train", "validation")}
    status = status_rows(root, specs)
    todo = [spec for spec, state in zip(specs, status, strict=True)
            if jobspec_matches(spec, args.tranche) and state["state"] != "trained"
            and (args.retry_failed or state["state"] != "failed")]
    if args.engine == "streams":
        groups = defaultdict(list)
        for spec in todo:
            key = tuple(spec[field] for field in ("task", "d", "k", "init", "learning_rate"))
            previous = prior_resume_point(root / "runs" / spec["run_id"])
            groups[(*key, previous[1]["step"] if previous else -1)].append(spec)
        batches = list(groups.values())
    else:
        batches = [[spec] for spec in todo]
    jobs = [(root / "runs", group, config, training, probe, args.device, args.engine,
             manifest["batch_hashes"], manifest.get("checkpoint_source_commit", manifest["code_commit"]))
            for group in batches]
    if args.workers == 1:
        for result in map(train_job, jobs):
            print(*result, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for result in pool.map(train_job, jobs):
                print(*result, flush=True)
    records = status_rows(root, specs)
    write_json(root / "status.json", records)


def run_evaluate(root, manifest, specs, split, args):
    selected = [row for row in status_rows(root, specs) if jobspec_matches(row, args.tranche)]
    unfinished = [row for row in selected if row["state"] not in ("trained", "failed")]
    if unfinished:
        raise RuntimeError(f"{len(unfinished)} runs have no resolved training outcome in {args.tranche}")
    failures = [row["run_id"] for row in selected if row["state"] == "failed"]
    if failures and not args.with_failures:
        raise RuntimeError(f"{len(failures)} failed runs; use --with-failures to explicitly evaluate survivors")
    config = manifest["config"]
    data = {task: examples(split["test"], task, args.device) for task in config["tasks"]}
    measured = []
    for row in selected:
        if row["state"] == "failed":
            continue
        directory = root / "runs" / row["run_id"]
        trained = read_json(directory / "trained.json")
        test = {}
        for endpoint in ("terminal", "best"):
            checkpoint = trained[f"{endpoint}_checkpoint"]
            if endpoint == "best" and checkpoint == trained["terminal_checkpoint"]:
                test["best"] = test["terminal"]
            else:
                test[endpoint] = evaluate(load_checkpoint(directory / checkpoint, row, config, args.device),
                                          data[row["task"]])
        measured.append({**trained, "test": test})
    write_json(root / f"evaluation-{args.tranche}.json",
               {"tranche": args.tranche, "planned": len(selected), "failed": failures,
                "evaluated_at_utc": utc_now(), "runs": measured})
    print(f"Evaluated {len(measured)} of {len(selected)} planned runs in {args.tranche}")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "pilot", "freeze", "amend-checkpoints", "train", "status", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"), choices=list(map(torch.device, ("cpu", "cuda"))))
    parser.add_argument("--engine", choices=("eager", "graph", "streams"), default="eager")
    parser.add_argument("--tranche", choices=("all", "core", "remaining", "diagnostic"), default="all")
    parser.add_argument("--pilot-steps", type=int, default=400)
    parser.add_argument("--pilot-report", action="append", type=Path, default=[])
    parser.add_argument("--execution-record", type=Path)
    parser.add_argument("--reason")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--with-failures", action="store_true")
    args = parser.parse_args()
    if args.device.type == "cpu" and args.engine != "eager":
        parser.error("CUDA graphs require --device cuda")
    if args.workers < 1 or (args.device.type == "cuda" and args.workers != 1):
        parser.error("Use positive worker counts and a single process for CUDA")
    return args


def main():
    args = arguments()
    root = args.root
    if args.action == "amend-checkpoints":
        if not args.reason:
            raise ValueError("The checkpoint amendment requires a recorded reason")
        register_checkpoint_source(root, args.reason, utc_now())
        return
    if args.action == "status":
        rows = status_rows(root, read_json(root / "plan.json"))
        for key in ("core", "remaining", "diagnostic"):
            states = [row["state"] for row in rows if row["tranche"] == key]
            print(key, {state: states.count(state) for state in sorted(set(states))})
        return
    if args.action == "plan":
        root.mkdir(parents=True, exist_ok=True)
        if (root / "manifest.json").exists():
            raise FileExistsError("Use a separate directory to export a draft plan")
        write_json(root / "plan.json", plan(read_json(args.config)))
        return
    runtime(args.device)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "pilot":
            pilot(root, read_json(args.config), args.device, args.engine, args.pilot_steps)
        elif args.action == "freeze":
            if not args.pilot_report or args.execution_record is None:
                raise ValueError("Archive the pilot and the planned execution commands before freezing")
            notes = read_json(args.execution_record)
            freeze(root, read_json(args.config), args.device, args.engine,
                   [read_json(path) for path in args.pilot_report], notes["commands"], utc_now(),
                   notes.get("deviations", ()))
        else:
            manifest, specs, split, probe = frozen_inputs(root)
            if manifest["hardware"]["device"] != str(args.device) or manifest["engine"] != args.engine:
                raise ValueError("Use the frozen device and engine")
            if manifest["hardware"]["torch"] != str(torch.__version__):
                raise ValueError("Use the frozen PyTorch build")
            with (root / "commands.jsonl").open("a") as commands:
                commands.write(json.dumps({"time_utc": utc_now(),
                                           "argv": [sys.executable, "-m", "toroidal.attempt2", *sys.argv[1:]]}) + "\n")
            start = time.perf_counter()
            if args.action == "train":
                run_train(root, manifest, specs, split, probe, args)
            else:
                run_evaluate(root, manifest, specs, split, args)
            print(f"{args.action}: {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
