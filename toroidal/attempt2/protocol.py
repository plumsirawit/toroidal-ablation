"""Attempt 2 plan, data fingerprints, and immutable run manifests."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import socket
import subprocess

import numpy as np
import torch

from toroidal.data import TASKS, make_split, split_digest
from toroidal.model import AdditionNet, matching_width, parameters, step_flops
from toroidal.run import batches, hardware


REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "configs/attempt2/study.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_hashes():
    files = [REPO / "toroidal" / name for name in ("model.py", "data.py", "run.py")]
    files.extend(Path(__file__).with_name(name)
                 for name in ("protocol.py", "metrics.py", "train.py", "parallel.py", "checkpoint.py", "__main__.py"))
    files.append(REPO / "tests/test_attempt2.py")
    return {str(path.relative_to(REPO)): digest(path.read_bytes()) for path in files}


def config_split(config):
    split = make_split(config["split_seed"])
    if split_digest(split) != config["split_hash"]:
        raise ValueError("The current data split does not match Attempt 1")
    return split


def plan(config):
    grid = [(int(d), k) for d, values in config["grid"].items() for k in values]
    regular, rest = ([pair for pair in grid if (pair[1] in (0, 1, pair[0])) == first]
                     for first in (True, False))
    result = []
    for tranche, points in (("core", regular), ("remaining", rest)):
        for d, k in points:
            for task in config["tasks"]:
                for seed in config["seeds"]:
                    result.append(specification(config, d, k, task, seed, tranche))
    diagnostic = config.get("diagnostic")
    if diagnostic:
        d, task = diagnostic["d"], diagnostic["task"]
        arms = ((0, "gaussian", diagnostic["small_lr"]),
                (1, "gaussian", diagnostic["small_lr"]),
                (1, "uniform", config["optimizer"]["lr"]),
                (1, "uniform", diagnostic["small_lr"]))
        for k, initializer, rate in arms:
            for seed in config["seeds"]:
                result.append(specification(config, d, k, task, seed, "diagnostic", initializer, rate))
    return result


def specification(config, d, k, task, seed, tranche, initializer="gaussian", rate=None):
    classes = TASKS[task]
    depth, base, batch = (config[key] for key in ("depth", "base_width", "batch_size"))
    width = matching_width(d, k, base, depth, classes)
    count = parameters(d, k, width, depth, classes)
    baseline = parameters(d, 0, base, depth, classes)
    rate = config["optimizer"]["lr"] if rate is None else rate
    prefix = "diagnostic" if tranche == "diagnostic" else "main"
    # Retain Attempt 1's 15 operations/parameter proxy for the Adam update.
    return {
        "run_id": f"{prefix}-{task}-d{d:03d}-k{k:03d}-{initializer}-lr{rate:g}-s{seed}",
        "tranche": tranche, "task": task, "d": d, "k": k,
        "classes": classes, "seed": seed, "depth": depth, "width": width,
        "init": initializer, "learning_rate": rate, "parameter_count": count,
        "relative_parameter_mismatch": (count - baseline) / baseline,
        "flops_per_step": step_flops(d, k, width, depth, classes, batch),
        "steps": config["stopping"]["steps"], "batch_size": batch,
    }


def build_model(spec, config, device="cpu"):
    keys = ("d", "k", "width", "depth", "classes", "seed")
    model = AdditionNet(**{key: spec[key] for key in keys})
    if spec["init"] == "uniform":
        rng = torch.Generator().manual_seed(spec["seed"] + config["diagnostic"]["phase_seed_offset"])
        with torch.no_grad():
            for table in (model.encoder_a, model.encoder_b):
                table.weight[:, -spec["k"]:].uniform_(-0.5, 0.5, generator=rng)
    actual_count = sum(value.numel() for value in model.parameters() if value.requires_grad)
    if actual_count != spec["parameter_count"]:
        raise ValueError(f"Analytic and actual parameter counts disagree for {spec['run_id']}")
    return model.to(device)


@lru_cache(maxsize=1)
def batch_indices(size, batch, steps, seed):
    order = batches(size, batch, seed + 1_000_000, torch.device("cpu"))
    return torch.stack([next(order) for _ in range(steps)])


def batch_digest(indices):
    return digest(indices.numpy().astype("<i8", copy=False).tobytes())


def diagnostic_split(split, config):
    rng = random.Random(config["latent_probe"]["seed"])
    return {name: rng.sample(split[name], config["latent_probe"]["size_per_split"])
            for name in ("train", "validation")}


def freeze(root, config, device, engine, pilot, commands, start_epoch, deviations=()):
    if config["optimizer"]["name"] != "Adam" or config["optimizer"]["weight_decay"] != 0:
        raise ValueError("Attempt 2 requires zero-decay Adam")
    if config["stopping"]["mode"] != "updates" or config["precision"] != "fp32":
        raise ValueError("Attempt 2 requires fixed updates and FP32")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError("This output directory already has a frozen manifest")
    split = config_split(config)
    specs = plan(config)
    verified = set()
    for spec in specs:
        key = (spec["d"], spec["k"], spec["task"])
        if key not in verified:
            build_model(spec, config)
            verified.add(key)
    if len({spec["run_id"] for spec in specs}) != len(specs):
        raise ValueError("Run IDs must be unique")
    fingerprints = {}
    for seed in config["seeds"]:
        indices = batch_indices(len(split["train"]), config["batch_size"],
                                config["stopping"]["steps"], seed)
        fingerprints[str(seed)] = batch_digest(indices)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    environment = hardware(device)
    environment.update(hostname=socket.gethostname(), numpy=np.__version__)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        environment["accelerator_memory_bytes"] = props.total_memory
        environment["cuda_driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True).strip()
    manifest = {
        "schema": 1, "config": config, "code_commit": git, "source_hashes": source_hashes(),
        "split_hash": split_digest(split), "batch_hashes": fingerprints,
        "hardware": environment, "engine": engine, "pilot": pilot, "commands": commands,
        "frozen_at_utc": start_epoch, "deviations": list(deviations),
        "restart_policy": "Resume from the latest complete model and Adam pair, or restart from seed if none exists.",
        "tranche_counts": {key: sum(s["tranche"] == key for s in specs)
                           for key in ("core", "remaining", "diagnostic")},
        "diagnostic_reuse_run_ids": [
            spec["run_id"] for spec in specs if spec["tranche"] == "core"
            and spec["d"] == 1 and spec["task"] == "modular"
        ] if config.get("diagnostic") else [],
        "plan_hash": digest(json.dumps(specs, sort_keys=True).encode()),
    }
    write_json(root / "plan.json", specs)
    write_json(root / "split.json", split)
    write_json(root / "probe_ids.json", diagnostic_split(split, config))
    write_json(root / "manifest.json", manifest)
    return manifest


def register_checkpoint_source(root, reason, utc):
    """Record an artifact-only handoff without rewriting the frozen study manifest."""
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    original = manifest["source_hashes"]
    revised = source_hashes()
    for name in ("toroidal/model.py", "toroidal/data.py", "toroidal/run.py",
                 "toroidal/attempt2/metrics.py", "toroidal/attempt2/parallel.py"):
        if original.get(name) != revised.get(name):
            raise ValueError(f"Checkpoint amendment cannot change shared computation: {name}")
    actual_commands = manifest["commands"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    target = root / "checkpoint-amendment.json"
    if target.exists():
        raise FileExistsError("The checkpoint amendment is already recorded")
    amendment = {
        "original_manifest_sha256": digest(manifest_path.read_bytes()),
        "original_code_commit": manifest["code_commit"],
        "plan_hash": manifest["plan_hash"],
        "source_commit": commit, "source_hashes": revised,
        "registered_at_utc": utc, "request": reason,
        "training_change": "None. Artifact format and recovery after interruption only.",
        "legacy_policy": "Keep all weights; Adam moments were not archived at positive updates.",
        "new_policy": "Save model and Adam sidecars at initialization, milestones and validation-selected steps.",
        "launch": actual_commands["launch"],
    }
    write_json(target, amendment)
    return amendment


def frozen_inputs(root):
    manifest = read_json(root / "manifest.json")
    specs = read_json(root / "plan.json")
    split = read_json(root / "split.json")
    current = source_hashes()
    if current != manifest["source_hashes"]:
        source_amendment = root / "checkpoint-amendment.json"
        if not source_amendment.is_file():
            raise ValueError("Restore the frozen training source before starting or resuming")
        amendment = read_json(source_amendment)
        if (amendment["original_manifest_sha256"] != digest((root / "manifest.json").read_bytes())
                or amendment["plan_hash"] != manifest["plan_hash"] or amendment["source_hashes"] != current):
            raise ValueError("Checkpoint source differs from the registered amendment")
        manifest["checkpoint_source_commit"] = amendment["source_commit"]
    if digest(json.dumps(specs, sort_keys=True).encode()) != manifest["plan_hash"]:
        raise ValueError("The run plan differs from the frozen plan")
    if split_digest(split) != manifest["split_hash"]:
        raise ValueError("The data split differs from the frozen split")
    return manifest, specs, split, read_json(root / "probe_ids.json")
