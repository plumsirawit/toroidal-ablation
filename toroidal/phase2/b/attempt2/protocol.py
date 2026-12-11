"""Fixed factorial grid, source fingerprints, and shuffled minibatch replay."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from toroidal.attempt2.protocol import REPO, batch_indices, batch_digest, read_json, write_json
from toroidal.phase2.b.protocol import code_commit, environment, now, stable_hash
from .data import TASKS
from .model import FACTORS, FactorialNet


CONFIG = REPO/"configs/phase2/b/attempt2/study.json"
FORMAT = "phase2b-attempt2-factorial-v1"


def source_hashes():
    parent = Path(__file__).parent
    paths = list(parent.glob("*.py"))
    paths.extend(REPO/name for name in (
        "toroidal/phase2/b/model.py","toroidal/phase2/b/optimization.py","toroidal/phase2/b/runner.py",
        "toroidal/phase2/b/group.py","toroidal/phase2/b/data.py","toroidal/phase2/b/metrics.py",
        "toroidal/phase2/b/protocol.py","toroidal/phase2/b/interpret.py","toroidal/attempt2/train.py",
        "toroidal/attempt2/protocol.py","toroidal/attempt2/checkpoint.py","toroidal/run.py","toroidal/model.py",
        "PHASE2B_ATTEMPT2.md","scripts/run_phase2_b_attempt2.sh","tests/test_phase2_b_attempt2.py",
    ))
    return {str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
            if p.parent!=parent or p.name in ("__init__.py","__main__.py","protocol.py","runner.py","model.py","data.py","stats.py","audit.py")}


def spec(cfg, panel, task, arm):
    forward,optimizer = FACTORS[arm]
    classes = TASKS[task]
    count = 1250 + cfg["depth"]*(11*cfg["width"]+5) + 6*sum(classes)
    group_forward = (cfg["depth"]+1)*5*forward
    forward_flops = cfg["depth"]*(22*cfg["width"]+10)+11*sum(classes)+5+group_forward
    group_backward = cfg["batch_size"]*(cfg["depth"]+1)*18*forward
    intrinsic_update = 250*11*optimizer
    dense = cfg["batch_size"]*(cfg["depth"]*(63*cfg["width"]+15)+39*sum(classes)+15)+15*count
    return {"run_id":f"p{panel['panel']:03d}-{task}-{arm}","panel":panel["panel"],"seed":panel["training"],
            "task":task,"arm":arm,"F":forward,"O":optimizer,"d":5,"width":cfg["width"],"depth":cfg["depth"],
            "coordinates":["x","y","z","u","v"],
            "classes":list(classes),"parameter_count":count,"batch_size":cfg["batch_size"],"steps":cfg["steps"],
            "estimated_forward_flops":forward_flops,"estimated_step_flops":dense+group_backward+intrinsic_update,
            "estimated_bracket_training_flops":group_backward,"estimated_intrinsic_adam_flops":intrinsic_update,
            "temporary_increment_bytes":250*5*4*optimizer,"adam_moment_bytes":2*count*4}


def plan(cfg, panels):
    return [spec(cfg,panel,task,arm) for panel in panels for task in cfg["tasks"] for arm in cfg["arms"]]


def build_model(row, device="cpu"):
    model = FactorialNet(row)
    if sum(p.numel() for p in model.parameters()) != row["parameter_count"]:
        raise ValueError("Factorial branch parameter count differs from the frozen plan")
    return model.to(device)


def cache_path(panel, cfg, cache):
    return cache/f"{panel['training']}-{panel['splits']['train']['size']}-{cfg['batch_size']}-{cfg['steps']}.npy"


def stream(panel, cfg, cache):
    destination = cache_path(panel,cfg,cache)
    if not destination.is_file():
        cache.mkdir(parents=True,exist_ok=True)
        indices = batch_indices(panel["splits"]["train"]["size"],cfg["batch_size"],cfg["steps"],panel["training"])
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.save(file,indices.numpy().astype("<i4"))
        temporary.replace(destination)
    return torch.from_numpy(np.load(destination))


def batch_hash(order):
    return batch_digest(order)


def state_hash(model):
    check = hashlib.sha256()
    for name,value in model.state_dict().items():
        check.update(name.encode())
        check.update(value.detach().cpu().numpy().astype("<f4",copy=False).tobytes())
    return check.hexdigest()


def execution_cells(config, plans, group_size):
    cells = [(task,arm) for task in config["tasks"] for arm in config["arms"]]
    lookup = {(r["panel"],r["task"],r["arm"]):r for r in plans}
    ids = sorted({r["panel"] for r in plans})
    for tranche,start in enumerate(range(0,len(ids),group_size)):
        selected = ids[start:start+group_size]
        offset = tranche*5 % len(cells)
        for task,arm in cells[offset:]+cells[:offset]:
            yield [lookup[p,task,arm] for p in selected]
