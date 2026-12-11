"""Seeds, deterministic backend settings, hashing, atomic packets and environment records."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from toroidal.attempt2.protocol import REPO, read_json, write_json
from toroidal.attempt3.protocol import code_commit, environment, now


STREAMS = ("init", "data", "time", "corruption", "generation")
FORMAT = "phase2d-d0-packet-v1"


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    package = Path(__file__).parent
    paths = sorted(package.glob("*.py")) + [REPO / "PHASE2_BRANCH_D.md", REPO / "tests/test_phase2_d.py"]
    return {str(p.relative_to(REPO)): file_hash(p) for p in paths if p.exists()}


def deterministic(device):
    """Reference backend settings: deterministic kernels, no TF32, FP32 training."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {"deterministic_algorithms": True, "tf32": False, "amp": False,
            "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "device": str(device)}


def seed_tree(entropy, count):
    """Training seed children and the shared evaluation child."""
    root = np.random.SeedSequence(entropy)
    children = root.spawn(count + 1)
    return children[:count], children[count]


def torch_seed(sequence):
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def stream_generators(sequence):
    """Independent CPU torch generators for the named streams of one training seed."""
    generators, seeds = {}, {}
    for name, child in zip(STREAMS, sequence.spawn(len(STREAMS))):
        seeds[name] = torch_seed(child)
        g = torch.Generator()
        g.manual_seed(seeds[name])
        generators[name] = g
    return generators, seeds


def generator_from(sequence):
    g = torch.Generator()
    g.manual_seed(torch_seed(sequence))
    return g


def save_atomic(value, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, destination)
    return file_hash(destination)


__all__ = ["REPO", "read_json", "write_json", "code_commit", "environment", "now", "stable_hash",
           "file_hash", "source_hashes", "deterministic", "seed_tree", "torch_seed", "stream_generators",
           "generator_from", "save_atomic", "STREAMS", "FORMAT"]
