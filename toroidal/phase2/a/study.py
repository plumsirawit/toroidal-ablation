"""Immutable plan, split records and reproducibility metadata."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

from .data import TASKS, digest, labels, make_data
from .model import Transformer, matched_width, parameter_count

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/phase2/a/study.json"
DEFAULT_OUTPUT = ROOT / "outputs/phase2/a"
SPLITS = ("train", "validation", "test")


def sha256(path):
    with open(path, "rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


@contextmanager
def atomic(path, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open(mode) as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(path, data):
    with atomic(path) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def source_hashes():
    sources = [CONFIG, ROOT / "PHASE2.md", ROOT / "PHASE2_BRANCH_A.md"]
    sources.extend(Path(__file__).parent.glob("*.py"))
    sources.extend((ROOT / "scripts").glob("phase2a*.sh"))
    sources.extend((ROOT / "tests").glob("test_phase2a*.py"))
    return {str(path.relative_to(ROOT)): sha256(path) for path in sorted(sources)}


def backend():
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "machine": platform.machine(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "threads": torch.get_num_threads(), "inter_op_threads": torch.get_num_interop_threads()}


def configure_cpu():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def run_id(spec):
    return f"{spec['task']}-d{spec['d']}-k{spec['k']}-s{spec['seed']}"


def plan(config):
    runs = []
    for task in config["tasks"]:
        rank, classes = TASKS[task]
        for dimension, geometry in config["periodic_coordinates"].items():
            d = int(dimension)
            for k in geometry:
                width = matched_width(rank, classes, d, k, config["depth"], config["baseline_width"])
                size = parameter_count(Transformer(rank, classes, d, k, width, 0, config["depth"]))
                for seed in config["seeds"]:
                    spec = dict(task=task, rank=rank, classes=classes, d=d, k=k, width=width,
                                depth=config["depth"], seed=seed, parameters=size,
                                tranche=d == config["tranche"]["d"] and k in config["tranche"]["k"])
                    runs.append(dict(spec, id=run_id(spec)))
    return runs


def prepare(output):
    data_path = output / "data"
    summary = {"vocabulary_seed": 241211, "initial_split_seed": 240612,
               "ranks": {}, "tasks": {}}
    for rank in (1, 2, 3):
        vocabulary, seed, splits = make_data(rank)
        summary["ranks"][str(rank)] = {"split_seed": seed, "vocabulary": vocabulary.tolist(),
                                       "vocabulary_hash": digest(vocabulary), "splits": {}}
        for name, (inputs, sums) in splits.items():
            group_count = len({tuple(sorted(row)) for row in inputs})
            summary["ranks"][str(rank)]["splits"][name] = dict(
                groups=group_count, examples=len(inputs), input_hash=digest(inputs))
            for task, (task_rank, classes) in TASKS.items():
                if task_rank != rank:
                    continue
                target = labels(sums, classes)
                task_splits = summary["tasks"].setdefault(task, {})
                task_splits[name] = {
                    "hash": digest(inputs, target),
                    "frequency": [np.bincount(column, minlength=classes).tolist()
                                  for column in target.T]}
                path = data_path / task / f"{name}.npz"
                if path.exists():
                    with np.load(path) as old:
                        if digest(old["inputs"], old["target"]) != digest(inputs, target):
                            raise RuntimeError(f"Existing split differs at {path}")
                else:
                    with atomic(path, "wb") as stream:
                        np.savez_compressed(stream, inputs=inputs, target=target)
    return summary


@lru_cache(maxsize=16)
def load_data(output, task, split, expected_hash):
    path = output / "data" / task / f"{split}.npz"
    with np.load(path) as archive:
        inputs, target = archive["inputs"], archive["target"]
    if digest(inputs, target) != expected_hash:
        raise RuntimeError(f"Split checksum mismatch at {path}")
    return torch.from_numpy(inputs), torch.from_numpy(target)


def freeze(output, summary, pilot):
    path = output / "manifest.json"
    manifest = dict(format_version=1, config=read_json(CONFIG), data=summary,
                    source=source_hashes(), backend=backend(), pilot=pilot,
                    revision=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                     cwd=ROOT, text=True).strip())
    manifest["runs"] = plan(manifest["config"])
    if path.exists():
        if read_json(path) != manifest:
            raise RuntimeError("Existing freeze differs")
    else:
        write_json(path, manifest)
    return manifest
