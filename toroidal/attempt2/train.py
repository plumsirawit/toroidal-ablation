"""Fixed-step zero-decay Adam training and restartable run records."""

from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from toroidal.data import examples
from toroidal.run import set_runtime
from .checkpoint import adam_path, load_pair, prior_resume_point, restore_prefix, save_pair, snapshot
from .metrics import check_finite, evaluate, latent_probe, validation_improves
from .protocol import batch_digest, batch_indices, build_model, read_json, write_json


GRAPH_STEPS = 20


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def runtime(device):
    set_runtime(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def make_optimizer(model, settings, rate, device):
    options = {"fused": True, "capturable": True} if device.type == "cuda" else {"foreach": True}
    return torch.optim.Adam(model.parameters(), lr=rate, betas=tuple(settings["betas"]),
                            eps=settings["eps"], weight_decay=0.0, **options)


def update(model, optimizer, data, batch):
    optimizer.zero_grad(set_to_none=True)
    x, y = data
    loss = F.cross_entropy(model(x[batch]), y[batch])
    loss.backward()
    squared = torch.stack(torch._foreach_norm([p.grad for p in model.parameters()])).square()
    gradient_norm = squared.sum().sqrt()
    optimizer.step()
    return gradient_norm


class StepEngine:
    """Replay complete sequential Adam updates with run-local CUDA graph buffers."""

    def __init__(self, model, optimizer, data, device, mode, graph_steps=GRAPH_STEPS):
        self.model, self.optimizer, self.data, self.device = model, optimizer, data, device
        self.mode = mode
        self.graph_steps = graph_steps
        self.graph = None
        self.warmed = False

    def eager(self, indices):
        return torch.stack([update(self.model, self.optimizer, self.data, row) for row in indices])

    def run(self, indices):
        indices = indices.to(self.device)
        if self.mode == "eager":
            return self.eager(indices)
        norms = []
        if not self.warmed:
            warm = min(len(indices), self.graph_steps)
            norms.append(self.eager(indices[:warm]))
            indices = indices[warm:]
            self.warmed = True
        full = len(indices) - len(indices) % self.graph_steps
        if full and self.graph is None:
            self.static_indices = torch.empty_like(indices[:self.graph_steps])
            self.static_indices.copy_(indices[:self.graph_steps])
            self.graph = torch.cuda.CUDAGraph()
            # Keep captured cuBLAS workspaces and allocator streams run-local.
            self.capture_stream = torch.cuda.Stream(device=self.device)
            with torch.cuda.graph(self.graph, stream=self.capture_stream):
                self.static_norms = self.eager(self.static_indices)
        for chunk in indices[:full].split(self.graph_steps):
            if len(chunk):
                self.static_indices.copy_(chunk)
                self.graph.replay()
                norms.append(self.static_norms.clone())
        if full < len(indices):
            norms.append(self.eager(indices[full:]))
        return torch.cat(norms)


def log_steps(config):
    terminal = config["stopping"]["steps"]
    return sorted({0, terminal, *range(0, terminal, config["log_every"]), *config["milestones"]})


def state_on_cpu(model):
    return {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}


def get_data(spec, splits, device):
    return {name: examples(ids, spec["task"], device) for name, ids in splits.items()}


def new_attempt(directory):
    directory.mkdir(parents=True, exist_ok=True)
    attempts = sorted(directory.glob("attempt-*"))
    for old in attempts:
        file = old / "status.json"
        if file.is_file():
            status = read_json(file)
            if status["state"] == "running":
                status.update(state="interrupted", ended_at_utc=utc_now(),
                              reason="Unfinished attempt detected on restart")
                write_json(file, status)
    path = directory / f"attempt-{len(attempts) + 1:03d}"
    path.mkdir()
    (path / "checkpoints").mkdir()
    return path


class RunRecorder:
    def __init__(self, directory, spec, started, source_commit):
        self.spec = spec
        self.directory = directory
        self.started = started
        self.resume = prior_resume_point(directory)
        self.attempt = new_attempt(directory)
        self.checkpoints = self.attempt / "checkpoints"
        self.status = {
            "run_id": spec["run_id"], "attempt": self.attempt.name, "state": "running",
            "started_at_utc": utc_now(), "completed_steps": 0, "last_finite_logged_step": None,
        }
        if source_commit is not None:
            self.status["source_commit"] = source_commit
        self.best = None
        self.record = None
        self.flush_status()

    def flush_status(self):
        write_json(self.attempt / "status.json", self.status)

    def fail(self, reason):
        self.status.update(state="failed", ended_at_utc=utc_now(), reason=reason)
        self.flush_status()

    def restore(self, model, optimizer, fingerprint):
        if self.resume is None:
            return
        old, pointer = self.resume
        if pointer["batch_digest"] != fingerprint or pointer["run_id"] != self.spec["run_id"]:
            raise ValueError("Checkpoint does not belong to the frozen run")
        self.record, self.best = restore_prefix(old, pointer, self.attempt)
        step = pointer["step"]
        model_state, optimizer_state = load_pair(self.checkpoints / f"{step:05d}.pt")
        model.load_state_dict(model_state)
        optimizer.load_state_dict(optimizer_state)
        if step and optimizer_updates(optimizer) != step:
            raise ValueError("Adam state does not match the resume step")
        self.best_state = load_pair(self.checkpoints / f"{self.best['step']:05d}.pt")
        self.started -= self.record["wall_seconds"]
        self.status.update(resumed_from=old.name, resumed_step=step,
                           completed_steps=step, last_finite_logged_step=step)
        self.flush_status()

    def persist_best(self):
        path = self.checkpoints / f"{self.best['step']:05d}.pt"
        if not path.is_file() or not adam_path(path).is_file():
            return save_pair(self.checkpoints, self.best["step"], self.best_state)
        return path

    def log(self, record, model, optimizer, checkpoint_steps, fingerprint):
        step = record["step"]
        milestone = step in checkpoint_steps
        improves = validation_improves(record, self.best)
        if milestone or improves:
            state = snapshot(model, optimizer)
            if milestone:
                save_pair(self.checkpoints, step, state)
            if improves:
                self.best, self.best_state = record, state
        record["wall_seconds"] = time.perf_counter() - self.started
        with gzip.open(self.attempt / "curve.jsonl.gz", "at", compresslevel=3) as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.record = record
        self.status["last_finite_logged_step"] = step
        if milestone:
            self.persist_best()
            write_json(self.attempt / "resume-point.json", {
                "run_id": self.spec["run_id"], "step": step, "best_step": self.best["step"],
                "batch_digest": fingerprint, "format": "pytorch-adam-sidecar-v1",
            })
            self.flush_status()

    def finish(self, fingerprint):
        spec, record, best = self.spec, self.record, self.best
        best_step = best["step"]
        self.persist_best()
        result = {
            **spec, "attempt": self.attempt.name, "batch_hash": fingerprint, "best_validation_step": best_step,
            "terminal": record, "best": best,
            "best_validation_gap": record["validation"]["loss"] - best["validation"]["loss"],
            "end_to_end_seconds": time.perf_counter() - self.started,
            "terminal_checkpoint": f"{self.attempt.name}/checkpoints/{spec['steps']:05d}.pt",
            "best_checkpoint": f"{self.attempt.name}/checkpoints/{best_step:05d}.pt",
            "terminal_optimizer": f"{self.attempt.name}/checkpoints/{spec['steps']:05d}.adam.pt",
            "best_optimizer": f"{self.attempt.name}/checkpoints/{best_step:05d}.adam.pt",
            "curve": f"{self.attempt.name}/curve.jsonl.gz", "finished_at_utc": utc_now(),
        }
        write_json(self.directory / "trained.json", result)
        self.status.update(state="trained", ended_at_utc=utc_now())
        self.flush_status()
        return result


def train_run(root, spec, config, split, probe, device, mode, expected_batch_hash=None,
              on_progress=None):
    results = train_group(root, [spec], config, split, probe, device, mode,
                          {str(spec["seed"]): expected_batch_hash}, on_progress)
    if not results:
        raise FloatingPointError(f"{spec['run_id']} did not finish training")
    return results[0]


def train_group(root, specs, config, split, probe, device, mode, fingerprints, on_progress=None, source_commit=None):
    started = time.perf_counter()
    done, active = [], []
    for spec in specs:
        directory = root / spec["run_id"]
        final_file = directory / "trained.json"
        if final_file.is_file():
            done.append(read_json(final_file))
        else:
            active.append(RunRecorder(directory, spec, started, source_commit))
    if not active:
        return done
    try:
        return done + _fit(active, config, split, probe, device, mode, fingerprints, on_progress)
    except Exception as error:
        for run in active:
            if run.status["state"] == "running":
                run.fail(f"{type(error).__name__}: {error}")
        raise


def _fit(runs, config, split, probe, device, mode, expected_hashes, on_progress):
    specs = [run.spec for run in runs]
    base = specs[0]
    # Labels and examples available to fitting are limited to these two splits.
    data = get_data(base, {key: split[key] for key in ("train", "validation")}, device)
    probe_data = get_data(base, probe, device)
    probe_pairs = tuple(probe_data[key][0] for key in ("train", "validation"))
    indices, fingerprints = [], []
    for spec in specs:
        index = batch_indices(len(data["train"][0]), spec["batch_size"], spec["steps"], spec["seed"])
        fingerprint = batch_digest(index)
        if expected_hashes.get(str(spec["seed"])) not in (None, fingerprint):
            raise ValueError("Batch order differs from the frozen fingerprint")
        indices.append(index)
        fingerprints.append(fingerprint)
    models = [build_model(spec, config, device) for spec in specs]
    rate = base["learning_rate"]
    if mode == "streams":
        from .parallel import StreamGroup
        engine = StreamGroup(models, config["optimizer"], rate, data["train"], device)
        series = torch.stack(indices, dim=1).to(device)
    else:
        model, = models
        optimizer = make_optimizer(model, config["optimizer"], rate, device)
        engine = StepEngine(model, optimizer, data["train"], device, mode)
        series, = indices

    optimizers = [item.optimizer for item in engine.engines] if mode == "streams" else [engine.optimizer]
    for run, model, optimizer, fingerprint in zip(runs, models, optimizers, fingerprints, strict=True):
        run.restore(model, optimizer, fingerprint)
    prior_steps = {run.record["step"] if run.record else -1 for run in runs}
    if len(prior_steps) != 1:
        raise ValueError("Concurrent trajectories must resume from the same update")
    resumed = prior_steps.pop()
    previous = max(resumed, 0)
    training_seconds = max(run.record["training_seconds"] if run.record else 0.0 for run in runs)
    checkpoint_steps = {0, base["steps"], *config["milestones"]}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in log_steps(config):
        if step <= resumed:
            continue
        norms = None
        if step:
            segment = time.perf_counter()
            norms = engine.run(series[previous:step]).detach().cpu().reshape(step - previous, len(runs))
            training_seconds += time.perf_counter() - segment
        for i, (run, model) in enumerate(zip(runs, models, strict=True)):
            if run.status["state"] != "running":
                continue
            run.status["completed_steps"] = step
            interval_stats = None
            if norms is not None:
                column = norms[:, i]
                finite = torch.isfinite(column)
                if not finite.all().item():
                    run.status["first_nonfinite_gradient_step"] = previous + int((~finite).nonzero()[0]) + 1
                    run.status["nonfinite_gradients"] = int((~finite).sum())
                    run.fail("Nonfinite gradient norm in logged interval")
                    continue
                interval_stats = {"mean": column.mean().item(), "max": column.max().item(),
                                  "nonfinite": 0, "updates": step - previous}
            record = {
                "step": step, "examples_processed": step * base["batch_size"],
                "flops": step * base["flops_per_step"], "training_seconds": training_seconds,
                "execution_group_size": len(runs),
                "train": evaluate(model, data["train"]), "validation": evaluate(model, data["validation"]),
                "gradient_norm": interval_stats, "classifier_weight_norm": model.decoder.weight.detach().norm().item(),
                "latent": latent_probe(model, probe_pairs, config["latent_probe"]["phase_histogram_bins"]),
            }
            try:
                check_finite(record)
            except FloatingPointError as error:
                run.fail(str(error))
                continue
            if device.type == "cuda":
                record["gpu_allocated_peak_bytes"] = torch.cuda.max_memory_allocated(device)
                record["gpu_reserved_peak_bytes"] = torch.cuda.max_memory_reserved(device)
                record["gpu_memory_scope"] = "execution_group"
            run.log(record, model, optimizers[i], checkpoint_steps, fingerprints[i])
            if step in checkpoint_steps and on_progress is not None:
                on_progress(run.spec, record)
        previous = step
        if not any(run.status["state"] == "running" for run in runs):
            return []

    updates = engine.updates_completed() if mode == "streams" else optimizer_updates(engine.optimizer)
    if updates != base["steps"]:
        raise RuntimeError("Adam did not complete exactly the planned updates for all parameters")
    return [run.finish(fingerprint)
            for run, fingerprint in zip(runs, fingerprints, strict=True)
            if run.status["state"] == "running"]


def optimizer_updates(optimizer):
    steps = {int(state["step"].item()) for state in optimizer.state.values()}
    if len(steps) != 1:
        raise RuntimeError("Parameter optimizer states disagree on update count")
    return steps.pop()


def load_checkpoint(path: Path, spec, config, device):
    model = build_model(spec, config, device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model
