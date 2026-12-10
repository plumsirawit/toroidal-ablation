"""Resolved grid, data fingerprints and step/accounting helpers."""

from datetime import datetime, timezone
from functools import lru_cache
import math
from pathlib import Path
import socket
import subprocess

import numpy as np
import torch

from toroidal.attempt2.protocol import (REPO, batch_digest, batch_indices, config_split,
                                        diagnostic_split, digest, read_json, write_json)
from toroidal.data import TASKS
from toroidal.model import matching_width, parameters, step_flops
from toroidal.run import hardware
from .model import DegreeNet


CONFIG = REPO / "configs/attempt3/study.json"
TRAINING_FILES = ("__main__.py", "protocol.py", "model.py", "optimization.py", "runner.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def source():
    files = [Path(__file__).with_name(name) for name in TRAINING_FILES]
    files.extend(REPO / path for path in (
        "toroidal/model.py", "toroidal/data.py", "toroidal/run.py", "toroidal/attempt2/train.py",
        "toroidal/attempt2/metrics.py", "toroidal/attempt2/protocol.py",
        "toroidal/attempt2/checkpoint.py", "tests/test_attempt3.py"))
    return {str(p.relative_to(REPO)): digest(p.read_bytes()) for p in files}


def code_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def plan(config):
    rows = []
    for arm, degrees in config["arms"].items():
        for task in config["tasks"]:
            for seed in config["seeds"]:
                k, classes = int(arm != "E00"), TASKS[task]
                width = matching_width(1, k, config["base_width"], config["depth"], classes)
                count = parameters(1, k, width, config["depth"], classes)
                rows.append({
                    "run_id": f"{arm}-{task}-s{seed}", "arm": arm, "task": task, "seed": seed,
                    "d": 1, "k": k, "fixed_degrees": degrees if isinstance(degrees, list) else None,
                    "fixed_product": math.prod(degrees) if isinstance(degrees, list) else None,
                    "learned": arm == "S00", "classes": classes, "width": width,
                    "backbone_parameters": count, "parameter_count": count + (27 if arm == "S00" else 0),
                    "backbone_flops_per_step": step_flops(1, k, width, config["depth"], classes, config["batch_size"]),
                })
    return rows


def create_model(spec, device="cpu"):
    model = DegreeNet(spec["k"], spec["width"], spec["classes"], spec["seed"], spec["fixed_degrees"])
    if sum(p.numel() for p in model.parameters()) != spec["backbone_parameters"]:
        raise ValueError("Unexpected backbone parameter count")
    return model.to(device)


def scheduled_layer(step, search):
    return (step - search["warmup"] - 1) % 3 if step > search["warmup"] else -1


def temperature(step, search):
    first = search["warmup"] + 1
    end = search["temperature_end_step"]
    return search["temperature_start"] * max(0., (end - step) / (end - first)) if step >= first else 0.


def log_steps(config):
    last = config["stopping"]["steps"]
    return sorted({0, last, *range(0, last, config["log_every"]), *config["milestones"]})


@lru_cache(maxsize=16)
def degree_stream(seed, steps, offset):
    rng = torch.Generator().manual_seed(seed + offset)
    return torch.rand((steps, 3), generator=rng, dtype=torch.float64)


def degree_digest(draws):
    return digest(draws.numpy().astype("<f8", copy=False).tobytes())


def environment(device):
    result = {**hardware(device), "hostname": socket.gethostname(), "numpy": np.__version__}
    if device.type == "cuda":
        result["gpu_query"] = subprocess.check_output([
            "nvidia-smi", "--query-gpu=driver_version,memory.total,memory.free,utilization.gpu",
            "--format=csv"], text=True).strip()
    return result


def work_counts(spec, completed, config):
    search = config["search"]
    selected = max(0, completed - search["warmup"]) if spec["learned"] else 0
    q, remainder = divmod(selected, 3)
    per_layer = [q + int(i < remainder) for i in range(3)]
    # Counterfactuals reuse the input prefix and the designated block's residual branch.
    w, c, b = spec["width"], spec["classes"], config["batch_size"]
    branch = 6*w + w + 8
    decoder_and_loss = 4*c + 6*c + 7
    conditional_flops = b * sum(
        updates * (branch + 9 * ((2-layer) * branch + decoder_and_loss + 2))
        for layer, updates in enumerate(per_layer))
    return {"backbone_updates": completed, "examples_processed": completed * b,
            "sampled_backbone_forwards": completed, "backbone_backwards": completed,
            "conditional_alternatives": 9*selected, "degree_backwards": selected,
            "degree_updates": per_layer,
            "estimated_flops": completed * spec["backbone_flops_per_step"] + conditional_flops
            + (completed * 108 if spec["learned"] else 0) + selected * 216}
