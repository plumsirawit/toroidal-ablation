"""Plan, immutable fingerprints and measured work accounting for Branch B."""

import json
from pathlib import Path

from toroidal.attempt2.protocol import REPO, batch_indices, batch_digest, digest, read_json, write_json
from toroidal.attempt3.protocol import code_commit, environment, now
from .data import CLASSES, OFFSETS
from .group import GROUPS
from .model import GroupNet


CONFIG = REPO/"configs/phase2/b/study.json"
FORMAT = "phase2-b-first-kind-v1"


def source_hashes():
    own = ("__init__.py", "__main__.py", "group.py", "model.py", "optimization.py", "data.py",
           "protocol.py", "runner.py", "metrics.py")
    shared = ("toroidal/model.py", "toroidal/data.py", "toroidal/run.py", "toroidal/attempt2/train.py",
              "toroidal/attempt2/protocol.py", "toroidal/attempt2/checkpoint.py", "toroidal/attempt3/protocol.py",
              "tests/test_phase2_b.py", "PHASE2.md", "PHASE2_BRANCH_B.md", "scripts/run_phase2_b.sh")
    paths = [Path(__file__).with_name(file) for file in own] + [REPO/file for file in shared]
    return {str(path.relative_to(REPO)):digest(path.read_bytes()) for path in paths}


def stable_hash(value):
    return digest(json.dumps(value, sort_keys=True).encode())


def spec(config, task, name, seed, width=None, final_step=None):
    group = GROUPS[name]
    d, rank = group.dimensions, group.rank
    width = config["width"] if width is None else width
    depth, batch = config["depth"], config["batch_size"]
    classes = CLASSES[task]
    c = sum(classes)
    count = 250*d + depth*(width*(2*d+1)+d) + (d+1)*c
    # Forward multiply-add pairs count as two; batch backward uses Phase I's
    # three times linear forward proxy. Tensor memory traffic is excluded.
    forward = depth*(4*d*width+2*width+2*d) + (2*d+1)*c + d
    group_forward = (depth+1)*(4*rank+1) if rank else 0
    linear_and_loss = batch*(depth*(12*d*width+3*width+3*d) + (6*d+9)*c + 3*d)
    group_backward = batch*(depth+1)*(12*rank+6) if rank else 0
    group_update = 250*(8*rank+3) if rank else 0
    return {"run_id":f"{task}-{name}-w{width}-s{seed}", "task":task, "group":name,
            "d":d, "rank":rank, "coordinates":list(group.coordinates), "seed":seed, "width":width,
            "classes":list(classes), "depth":depth, "batch_size":batch,
            "steps":config["steps"] if final_step is None else final_step, "parameter_count":count,
            "estimated_inference_flops":forward+group_forward,
            "estimated_step_flops":linear_and_loss+group_backward+15*count+group_update,
            "group_forward_proxy":group_forward, "group_training_proxy":group_backward+group_update}


def plan(config):
    return [spec(config,task,group,seed) for task in config["tasks"]
            for group in config["groups"] for seed in config["seeds"]]


def build_model(specification, device="cpu"):
    model = GroupNet(*(specification[k] for k in ("group","width","depth","classes","seed")))
    if sum(p.numel() for p in model.parameters()) != specification["parameter_count"]:
        raise ValueError("Matched architecture parameter count is incorrect")
    return model.to(device)


def checkpoints(specification, config):
    extension = config["diagnostic"]["additional_milestones"] if specification["steps"] > config["steps"] else []
    return {*config["milestones"], *extension, specification["steps"]}


def schedule(specification, config):
    return sorted(checkpoints(specification,config) | set(range(0,specification["steps"],config["log_every"])))


def batch_order(config, size, seed, steps):
    return batch_indices(size,config["batch_size"],steps,seed)


def manifest(config, data, resolved, pilot, device, argv):
    size = data["partitions"]["train"]["size"]
    lengths = (config["steps"],config["diagnostic"]["steps"])
    fingerprints = {str(s):{str(t):batch_digest(batch_order(config,size,s,t)) for t in lengths}
                    for s in config["seeds"]}
    body = {
        "format":FORMAT, "config":config, "data":data, "class_offsets":OFFSETS,
        "hardware":environment(device), "device":str(device), "environment_commands":argv,
        "source_revision":code_commit(), "sources":source_hashes(), "created_utc":now(),
        "plan_hash":stable_hash(resolved), "batch_hashes":fingerprints, "pilot":pilot,
        "precision_details":"FP32 training with AMP and TF32 disabled",
        "capacity_gate":"Per task, trigger if any width-128 group mean terminal train joint accuracy is below 0.80 "
                        "or either Euclidean group mean terminal validation joint accuracy is below 0.50. "
                        "Unavailable runs are recorded and trigger the balanced diagnostic if means cannot be computed.",
    }
    return {**body,"freeze_id":stable_hash(body)}
