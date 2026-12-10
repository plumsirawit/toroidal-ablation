"""Attempt 3 training, resumable checkpoint transactions and frozen evaluation."""

import gzip
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from toroidal.attempt2.checkpoint import copy_tensors, save_atomic
from toroidal.attempt2.metrics import evaluate, validation_improves
from toroidal.attempt2.parallel import StreamGroup
from toroidal.attempt2.train import StepEngine, make_optimizer, new_attempt, optimizer_updates
from toroidal.data import examples
from toroidal.model import periodic_features
from .model import DeployedModel
from .optimization import DegreeSelection, SearchEngine
from .protocol import (batch_digest, batch_indices, create_model, degree_digest, degree_stream,
                       log_steps, now, read_json, scheduled_layer, temperature, work_counts, write_json)


@torch.inference_mode()
def latent_diagnostics(model, probes, degrees, bins):
    pairs = torch.cat(probes)
    built = torch.stack(model.states(model.embed(pairs), degrees))
    raw = built.cpu().numpy()
    feature_norms = periodic_features(built, model.k).norm(dim=-1).cpu().numpy() if model.k else None
    output = {}
    for name, indices in (("train", slice(0, len(probes[0]))), ("validation", slice(len(probes[0]), None))):
        layers = []
        for i, state in enumerate(raw[:, indices]):
            values = state[:, 0].astype(np.float64)
            rms = float(np.sqrt(np.mean(values**2)))
            if model.k:
                norms = feature_norms[i, indices]
                summary = {"periodic_lift_rms": rms,
                           "periodic_feature_rms": float(np.sqrt(np.mean(norms**2))),
                           "periodic_feature_max": float(norms.max()),
                           "wrapped_phase_histogram": np.histogram(values % 1, bins=bins, range=(0, 1))[0].tolist()}
            else:
                summary = {"real_coordinate_rms": rms, "real_vector_norm_mean": float(np.abs(values).mean())}
            layers.append(summary)
        output[name] = layers
    return output


def packet(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def step_path(directory, step):
    return directory / "checkpoints" / f"{step:05d}.pt"


def resume_point(directory):
    for previous in sorted(directory.glob("attempt-*/resume.json"), reverse=True):
        marker = read_json(previous)
        if all(step_path(previous.parent, marker[key]).is_file() for key in ("step", "best_step")):
            return previous.parent, marker
    return None


class Recorder:
    def __init__(self, directory, spec, model, optimizer, selector, stream_ids, freeze_id):
        self.directory, self.spec, self.model, self.optimizer = directory, spec, model, optimizer
        self.selector, self.stream_ids, self.freeze_id = selector, stream_ids, freeze_id
        self.started = time.perf_counter()
        self.training_seconds = 0.
        self.best = self.record = None
        previous = resume_point(directory)
        self.path = new_attempt(directory)
        self.status = {"run_id": spec["run_id"], "state": "running", "started_at_utc": now(),
                       "last_logged_step": None, "attempt": self.path.name}
        (self.path / "trajectory").mkdir()
        if previous is not None:
            self.restore(*previous)
        self.save_status()

    def restore(self, path, marker):
        self.record = self.load(step_path(path, marker["step"]))
        self.best = packet(step_path(path, marker["best_step"]))["metrics"]
        self.best_packet = packet(step_path(path, marker["best_step"]))
        step = marker["step"]
        self.training_seconds = self.record["training_seconds"]
        self.started -= self.record["wall_seconds"]
        # Retain the old attempt and publish only its committed prefix in the new one.
        with gzip.open(path / "curve.jsonl.gz", "rt") as src, gzip.open(self.curve, "wt", compresslevel=3) as dst:
            for line in src:
                previous = json.loads(line)["step"]
                if previous > step:
                    break
                dst.write(line)
                if previous == step:
                    break
        for folder in ("checkpoints", "trajectory"):
            for item in (path / folder).iterdir():
                if item.suffix in (".pt", ".npz") and int(item.stem) <= step:
                    (self.path / folder / item.name).hardlink_to(item)
        self.status.update(resumed_from=path.name, resumed_step=step, last_logged_step=step)
        write_json(self.path / "resume.json", marker)

    @property
    def curve(self):
        return self.path / "curve.jsonl.gz"

    def save_status(self):
        write_json(self.path / "status.json", self.status)

    def fail(self, reason, update=None):
        self.status.update(state="failed", reason=reason, first_failed_update=update, ended_at_utc=now())
        self.save_status()

    def payload(self, record):
        return {
            "schema": 1, "spec": self.spec, "freeze_id": self.freeze_id,
            "step": record["step"], "next_batch_index": record["step"], "stream_ids": self.stream_ids,
            "model": copy_tensors(self.model.state_dict()),
            "backbone_adam": copy_tensors(self.optimizer.state_dict()),
            "selection": copy_tensors(self.selector.state_dict()) if self.selector else None,
            "degree_adam": [copy_tensors(a.state_dict()) for a in self.selector.optimizers] if self.selector else [],
            "metrics": record, "map_degrees": record["map_degrees"],
            "best_validation_step": self.best["step"],
            "best_validation_record": self.best,
            "best_path": str(step_path(self.path, self.best["step"]).relative_to(self.path)),
        }

    def load(self, path):
        value = packet(path)
        if (value["spec"] != self.spec or value["stream_ids"] != self.stream_ids
                or value["freeze_id"] != self.freeze_id or value["next_batch_index"] != value["step"]):
            raise ValueError("Checkpoint and frozen run identities differ")
        self.model.load_state_dict(value["model"])
        self.optimizer.load_state_dict(value["backbone_adam"])
        if self.selector:
            self.selector.load_state_dict(value["selection"])
            for opt, state in zip(self.selector.optimizers, value["degree_adam"], strict=True):
                opt.load_state_dict(state)
        return value["metrics"]

    def archive_interval(self, record, observations, config, previous):
        step = record["step"]
        if self.selector and observations is not None:
            path = self.path / "trajectory" / f"{step:05d}.npz"
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(
                    stream, step=np.arange(previous + 1, step + 1, dtype=np.int32),
                    degrees=observations[:, :3].astype(np.int8),
                    layer=np.asarray([scheduled_layer(i, config["search"]) for i in range(previous+1, step+1)],
                                     dtype=np.int8),
                    sampled_loss=observations[:, 3], backbone_gradient_norm=observations[:, 4],
                    degree_gradient_norm=observations[:, 5], conditional_objective=observations[:, 6],
                    conditional_losses=observations[:, 7:],
                )
            temporary.replace(path)
        with gzip.open(self.curve, "at", compresslevel=3) as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def log(self, step, previous, observations, data, probes, config, device):
        if self.selector:
            selection = self.selector.describe()
            map_degrees = selection["map_degrees"]
        else:
            selection = None
            map_degrees = self.spec["fixed_degrees"]
        model = DeployedModel(self.model, map_degrees)
        with torch.inference_mode():
            metrics = {
                "step": step, **work_counts(self.spec, step, config), "map_degrees": map_degrees,
                "map_product": math.prod(map_degrees) if map_degrees is not None else None,
                "selection": selection, "training_seconds": self.training_seconds,
                "train": evaluate(model, data["train"]), "validation": evaluate(model, data["validation"]),
                "classifier_weight_norm": self.model.decoder.weight.norm().item(),
                "latent": latent_diagnostics(self.model, probes, map_degrees,
                                             config["latent_probe"]["phase_histogram_bins"]),
            }
        if not all(math.isfinite(metrics[key]["loss"]) for key in ("train", "validation")):
            raise FloatingPointError("Nonfinite loss at deterministic evaluation")
        if observations is not None:
            norms = observations[:, 4] if self.selector else observations
            metrics.update(gradient_norm={"mean": float(np.mean(norms)), "max": float(np.max(norms)),
                                          "nonfinite": 0, "updates": len(norms)})
            if self.selector:
                scheduled = np.arange(previous+1, step+1) > config["search"]["warmup"]
                metrics.update(sampled_training_loss=float(np.mean(observations[:, 3])),
                               conditional_objective=float(np.mean(observations[scheduled, 6]))
                               if scheduled.any() else None,
                               conditional_loss_by_degree=np.mean(observations[scheduled, 7:], axis=0).tolist()
                               if scheduled.any() else None)
        if device.type == "cuda":
            metrics["gpu_allocated_peak_bytes"] = torch.cuda.max_memory_allocated(device)
            metrics["gpu_reserved_peak_bytes"] = torch.cuda.max_memory_reserved(device)
        metrics["wall_seconds"] = time.perf_counter() - self.started
        self.record = metrics
        if validation_improves(metrics, self.best):
            self.best = metrics
            self.best_packet = self.payload(metrics)
        self.archive_interval(metrics, observations, config, previous)
        self.status["last_logged_step"] = step
        if step in config["milestones"] or step == config["stopping"]["steps"]:
            best_path = step_path(self.path, self.best["step"])
            if self.best["step"] != step and not best_path.is_file():
                save_atomic(self.best_packet, best_path)
            save_atomic(self.best_packet if self.best["step"] == step else self.payload(metrics), step_path(self.path, step))
            write_json(self.path / "resume.json", {"step": step, "best_step": self.best["step"]})
            self.save_status()
            print(f"{self.spec['run_id']} step={step} wall={metrics['wall_seconds']:.2f}s", flush=True)

    def finish(self, config):
        step = self.record["step"]
        if optimizer_updates(self.optimizer) != step:
            raise RuntimeError("Unexpected backbone Adam update count")
        if self.selector:
            expected = work_counts(self.spec, step, config)["degree_updates"]
            for optimizer, count in zip(self.selector.optimizers, expected, strict=True):
                if (optimizer_updates(optimizer) if optimizer.state else 0) != count:
                    raise RuntimeError("Unexpected layer Adam update count")
        write_json(self.directory / "trained.json", {
            **self.spec, "attempt": self.path.name, "terminal": self.record, "best": self.best,
            "terminal_path": str(step_path(self.path, step).relative_to(self.directory)),
            "best_path": str(step_path(self.path, self.best["step"]).relative_to(self.directory)),
            "curve_path": str(self.curve.relative_to(self.directory)), "stream_ids": self.stream_ids,
            "end_to_end_seconds": time.perf_counter() - self.started,
        })
        self.status.update(state="trained", ended_at_utc=now())
        self.save_status()


def run_group(root, specs, config, fit_split, probe, device, engine_kind, manifest):
    total = config["stopping"]["steps"]
    task = specs[0]["task"]
    data = {key: examples(fit_split[key], task, device) for key in ("train", "validation")}
    probes = tuple(examples(probe[key], task, device)[0] for key in ("train", "validation"))
    models = [create_model(spec, device) for spec in specs]
    learned = specs[0]["learned"]
    if learned or engine_kind == "eager":
        model, = models
        optimizer = make_optimizer(model, config["optimizer"], config["optimizer"]["lr"], device)
        selector = DegreeSelection(config, device) if learned else None
        engine = SearchEngine(model, optimizer, selector, data["train"], device, engine_kind) if learned else (
            StepEngine(model, optimizer, data["train"], device, "eager"))
        optimizers = [optimizer]
    else:
        selector = None
        engine = StreamGroup(models, config["optimizer"], config["optimizer"]["lr"], data["train"], device)
        optimizers = [unit.optimizer for unit in engine.engines]
    order, runs, draws = [], [], None
    for spec, model, opt in zip(specs, models, optimizers, strict=True):
        seed = spec["seed"]
        indices = batch_indices(len(fit_split["train"]), config["batch_size"], total, seed)
        fingerprint = batch_digest(indices)
        if fingerprint != manifest["batch_hashes"][str(seed)]:
            raise ValueError("Batch fingerprint differs from the frozen sequence")
        ids = {"batch_seed": seed + 1000000, "batch_hash": fingerprint, "model_seed": seed}
        if learned:
            uniforms = degree_stream(seed, total, config["search"]["seed_offset"])
            sha = degree_digest(uniforms)
            if sha != manifest["degree_hashes"][str(seed)]:
                raise ValueError("Degree fingerprint differs from the frozen sequence")
            ids.update(degree_seed=seed + config["search"]["seed_offset"], degree_hash=sha)
            draws = uniforms.to(device)
        order.append(indices)
        runs.append(Recorder(root / spec["run_id"], spec, model, opt, selector, ids, manifest["freeze_id"]))

    interval_start = {run.record["step"] if run.record else -1 for run in runs}
    resumed, = interval_start
    previous = max(0, resumed)
    schedule = [scheduled_layer(step, config["search"]) for step in range(1, total+1)] if learned else []
    temperatures = torch.tensor([temperature(step, config["search"]) for step in range(1, total+1)],
                                dtype=torch.float32, device=device) if learned else None
    indices = (order[0] if learned or engine_kind == "eager" else torch.stack(order, dim=1)).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in log_steps(config):
        if step <= resumed:
            continue
        observations = None
        if step:
            start = time.perf_counter()
            if learned:
                observations = torch.stack([engine.run_step(indices[i], draws[i], schedule[i], temperatures[i])
                                            for i in range(previous, step)]).detach().cpu().numpy()
            else:
                observations = engine.run(indices[previous:step]).detach().cpu().numpy()
                if engine_kind == "eager":
                    observations = observations[:, None]
            duration = time.perf_counter() - start
            for run in runs:
                run.training_seconds += duration
        for i, run in enumerate(runs):
            if run.status["state"] != "running":
                continue
            view = observations if learned or observations is None else observations[:, i]
            if view is not None:
                finite = np.isfinite(view).all(axis=-1) if learned else np.isfinite(view)
                if not finite.all():
                    run.fail("Nonfinite sampled loss or gradient norm", previous + int(np.flatnonzero(~finite)[0]) + 1)
                    continue
            try:
                run.log(step, previous, view, data, probes, config, device)
            except FloatingPointError as error:
                run.fail(str(error), step)
        if not any(run.status["state"] == "running" for run in runs):
            return
        previous = step
    for run in runs:
        if run.status["state"] == "running":
            run.finish(config)


def test_checkpoint(path, spec, config, test, device):
    value = packet(path)
    model = create_model(spec, device)
    model.load_state_dict(value["model"])
    return evaluate(DeployedModel(model, value["map_degrees"]), test)
