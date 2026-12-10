"""Train a frozen sweep or evaluate its saved final checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

import torch
import torch.nn.functional as F

from .data import TASKS, examples, make_split, split_digest
from .model import AdditionNet, matching_width, step_flops


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def source_digest():
    digest = hashlib.sha256()
    for name in ("data.py", "model.py", "run.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def hardware(device):
    cpu_lines = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next((line.split(":", 1)[1].strip() for line in cpu_lines
                if line.startswith("model name")), platform.processor())
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "cpu": cpu,
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
    }


def set_runtime(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cuda.matmul.allow_tf32 = False


def plan_runs(config, grid):
    d, depth, batch = (config[key] for key in ("d", "depth", "batch_size"))
    for seed in config["seeds"]:
        for task in config["tasks"]:
            classes = TASKS[task]
            for k in grid:
                width = matching_width(d, k, config["base_width"], depth, classes)
                cost = step_flops(d, k, width, depth, classes, batch)
                steps = config["budget_flops"] // cost
                if steps < 1:
                    raise ValueError("Training budget does not cover one optimizer step")
                yield {
                    "task": task, "classes": classes, "d": d, "k": k, "width": width,
                    "depth": depth, "seed": seed, "batch_size": batch, "steps": steps,
                    "flops_per_step": cost, "learning_rate": config["learning_rate"],
                    "weight_decay": config["weight_decay"], "budget_flops": config["budget_flops"],
                }


@torch.inference_mode()
def measure(model, data):
    loss_sum, correct = 0.0, 0
    pairs, targets = data
    for batch, labels in zip(pairs.split(2048), targets.split(2048), strict=True):
        logits = model(batch)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return {"loss": loss_sum / len(targets), "accuracy": correct / len(targets)}


def build_model(spec, device):
    keys = ("d", "k", "width", "depth", "classes", "seed")
    return AdditionNet(**{key: spec[key] for key in keys}).to(device)


def batches(size, batch_size, seed, device):
    rng = torch.Generator().manual_seed(seed)
    while True:
        order = torch.randperm(size, generator=rng).to(device)
        yield from order[:size - size % batch_size].split(batch_size)


def run_name(spec):
    return f"{spec['task']}-k{spec['k']:02d}-s{spec['seed']}"


def train_one(job):
    spec, config, split, device_name, root, environment = job
    device = torch.device(device_name)
    set_runtime(device)
    name = run_name(spec)
    run_path = root / "runs" / f"{name}.json"
    checkpoint = root / "checkpoints" / f"{name}.pt"
    log_path = root / "logs" / f"{name}.jsonl"
    if run_path.exists() and log_path.exists() and (checkpoint.exists() or not config["save_checkpoints"]):
        return name + " (existing)"

    train = examples(split["train"], spec["task"], device)
    validation = examples(split["validation"], spec["task"], device)
    model = build_model(spec, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"],
                                  weight_decay=spec["weight_decay"], foreach=True)
    indices = batches(len(train[0]), spec["batch_size"], spec["seed"] + 1_000_000, device)
    if spec["batch_size"] > len(train[0]):
        raise ValueError("Batch size exceeds training split")
    trainable = sum(t.numel() for t in model.parameters() if t.requires_grad)
    total_steps = spec["steps"]
    cost = spec["flops_per_step"]
    training_seconds = 0.0
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gradient_norms = []
    previous_step = 0
    training_peak = None

    temporary = log_path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as raw:
        for step in range(total_steps + 1):
            if step:
                batch = next(indices)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(train[0][batch]), train[1][batch])
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), math.inf,
                                                       error_if_nonfinite=True)
                gradient_norms.append(norm.detach())
                optimizer.step()
            if step not in (0, total_steps) and step % config["log_every"]:
                continue
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                if step:
                    current = torch.cuda.max_memory_allocated(device)
                    training_peak = current if training_peak is None else max(training_peak, current)
            if step:
                training_seconds += time.perf_counter() - segment_start
            norms = torch.stack(gradient_norms) if gradient_norms else None
            record = {
                "step": step, "training_flops": step * cost,
                "train": measure(model, train), "validation": measure(model, validation),
                "gradient_norm_mean": norms.mean().item() if norms is not None else None,
                "gradient_norm_max": norms.max().item() if norms is not None else None,
                "gradient_norm_count": step - previous_step,
                "training_seconds": training_seconds,
                "peak_accelerator_bytes": training_peak,
            }
            raw.write(json.dumps(record, allow_nan=False) + "\n")
            raw.flush()
            gradient_norms.clear()
            previous_step = step
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            segment_start = time.perf_counter()
    temporary.replace(log_path)
    if config["save_checkpoints"]:
        temporary_checkpoint = checkpoint.with_suffix(".pt.tmp")
        torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temporary_checkpoint)
        temporary_checkpoint.replace(checkpoint)
    write_json(run_path, {
        **spec, **record, "parameter_count": trainable, "hardware": environment,
        "end_to_end_seconds": time.perf_counter() - start,
    })
    return name


def evaluate(root, config, split, device):
    if not config["save_checkpoints"]:
        raise ValueError("Evaluation requires saved checkpoints")
    expected = list(plan_runs(config, config["k_values"]))
    for spec in expected:
        name = run_name(spec)
        for path in (root / "runs" / f"{name}.json", root / "checkpoints" / f"{name}.pt"):
            if not path.is_file():
                raise FileNotFoundError(f"Complete all training before accessing test metrics: {path}")
    data = {task: examples(split["test"], task, device) for task in config["tasks"]}
    results = []
    for spec in expected:
        name = run_name(spec)
        row = json.loads((root / "runs" / f"{name}.json").read_text())
        model = build_model(spec, device)
        state = torch.load(root / "checkpoints" / f"{name}.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        row["test"] = measure(model, data[spec["task"]])
        results.append(row)
    write_json(root / "results.json", results)
    print(f"Evaluated {len(results)} final checkpoints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "train", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    specs = list(plan_runs(config, config["k_values"]))
    if args.stage == "plan":
        print(json.dumps(specs, indent=2))
        return

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and args.workers != 1:
        parser.error("Use one worker for one CUDA device")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.stage == "evaluate" and not config["save_checkpoints"]:
        parser.error("This configuration has no test-evaluable checkpoints")
    device = torch.device(device_name)
    set_runtime(device)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        split = make_split(config["split_seed"])
        environment = hardware(device)
        manifest = {
            "config": config, "split_hash": split_digest(split),
            "source_hash": source_digest(), "hardware": environment,
        }
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Experiment directory belongs to a different config, source or runtime")
        elif args.stage == "train":
            write_json(manifest_path, manifest)
        else:
            raise FileNotFoundError(manifest_path)

        if args.stage == "evaluate":
            evaluate(root, config, split, device)
            return

        write_json(root / "split.json", split)
        with (root / "commands.jsonl").open("a") as history:
            history.write(json.dumps([sys.executable, "-m", "toroidal.run", *sys.argv[1:]]) + "\n")
        for folder in ("runs", "logs", "checkpoints"):
            (root / folder).mkdir(exist_ok=True)
        jobs = [(spec, config, split, device_name, root, environment) for spec in specs]
        if args.workers == 1:
            for name in map(train_one, jobs):
                print(name, flush=True)
        else:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
                for name in pool.map(train_one, jobs):
                    print(name, flush=True)


if __name__ == "__main__":
    main()
