"""Single-trajectory training and durable continuation."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import resource
from time import perf_counter

import torch
from torch.nn import functional as F

from .model import Transformer
from .study import atomic, load_data, read_json, sha256, write_json


class CyclingSampler:
    """One continuous stream of deterministic, independently shuffled epochs."""
    def __init__(self, size, seed):
        self.size = size
        self.generator = torch.Generator().manual_seed(seed + 300_000)
        self.order = torch.empty(0, dtype=torch.long)
        self.cursor = 0

    def batch(self, count):
        segments = []
        while count:
            if self.cursor == len(self.order):
                self.order = torch.randperm(self.size, generator=self.generator)
                self.cursor = 0
            take = min(count, len(self.order) - self.cursor)
            segments.append(self.order[self.cursor:self.cursor + take])
            self.cursor += take
            count -= take
        return segments[0] if len(segments) == 1 else torch.cat(segments)

    def state_dict(self):
        return dict(generator=self.generator.get_state(), order=self.order, cursor=self.cursor)

    def load_state_dict(self, state):
        self.generator.set_state(state["generator"])
        self.order = state["order"]
        self.cursor = state["cursor"]


def new_model(spec):
    return Transformer(**{name: spec[name] for name in
                          ("rank", "classes", "d", "k", "width", "seed", "depth")})


def optimizer_for(model, config):
    return torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                            betas=tuple(config["adam_betas"]), eps=config["adam_epsilon"],
                            weight_decay=0, foreach=False, fused=False)


def update(model, optimizer, inputs, target):
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    if not loss.isfinite():
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.inference_mode()
def evaluate(model, split, batch_size, sample=None):
    inputs, target = split
    if sample is not None:
        inputs, target = inputs[sample], target[sample]
    rank = target.shape[1]
    correct = torch.zeros(rank, dtype=torch.long)
    joint = 0
    loss = margin = brier = 0.0
    for x, y in zip(inputs.split(batch_size), target.split(batch_size)):
        logits = model(x)
        truth = logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        competing = logits.scatter(-1, y.unsqueeze(-1), -torch.inf).amax(-1)
        good = logits.argmax(-1) == y
        correct += good.sum(0)
        joint += good.all(1).sum().item()
        loss += F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum").item()
        margin += (truth - competing).sum().item()
        prob = logits.softmax(-1)
        brier += (prob.square().sum(-1) + 1 - 2 * prob.gather(-1, y[..., None]).squeeze(-1)).sum().item()
    count = len(inputs)
    return dict(examples=count, loss=loss / (count * rank), margin=margin / (count * rank),
                brier=brier / (count * rank), component=(correct / count).tolist(), joint=joint / count)


@torch.no_grad()
def stability(model, inputs):
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not all(gradient.isfinite().all().item() for gradient in gradients):
        raise FloatingPointError("Nonfinite gradient")
    z = model.embed(inputs[:16])
    layers = []
    for layer in (None, *model.blocks):
        if layer is not None:
            z = layer(z, model.features, None)
        real, phase = z.split((model.d - model.k, model.k), dim=-1)
        layers.append(dict(feature_norm=model.features(z).norm(dim=-1).mean().item(),
                           real_rms=real.square().mean().sqrt().item() if real.numel() else None,
                           max_abs_lift=phase.abs().max().item() if phase.numel() else None))
    return dict(layers=layers, gradient_norm=sum(g.square().sum().item() for g in gradients) ** 0.5,
                decoder_weight_norms=[head.weight.norm().item() for head in model.heads])


def cost_proxy(spec, length=5):
    """Count dense multiply-adds and trig evaluations separately from scalar ops."""
    d, k, w, depth = [spec[key] for key in ("d", "k", "width", "depth")]
    features = d + k
    block = 2 * (length * (96 * features + 32 * d + w * (features + d))
                 + 2 * 32 * length ** 2)
    head = 2 * features * spec["rank"] * spec["classes"]
    forward = depth * block + head
    trig = 2 * k * (2 * depth * length + 1)
    return dict(dense_forward_flops_per_example=forward,
                dense_training_flops_per_example=3 * forward,
                adam_scalar_ops_per_update=15 * spec["parameters"],
                forward_sin_cos_evaluations_per_example=trig)


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def fit(output, manifest, manifest_hash, spec):
    directory = output / "runs" / spec["id"]
    with exclusive(directory / "run.lock"):
        return fit_locked(output, manifest, manifest_hash, spec, directory)


def run_one(output, manifest, manifest_hash, spec):
    print(f"Starting {spec['id']}", flush=True)
    result = fit(output, manifest, manifest_hash, spec)
    print(f"Finished {spec['id']} at step {result['terminal']['step']}", flush=True)


def fit_locked(output, manifest, manifest_hash, spec, directory):
    config = manifest["config"]
    task = spec["task"]
    task_splits = manifest["data"]["tasks"][task]
    train, validation = [
        load_data(output, task, name, task_splits[name]["hash"])
        for name in ("train", "validation")
    ]
    model = new_model(spec)
    optimizer = optimizer_for(model, config)
    sampler = CyclingSampler(len(train[0]), spec["seed"])
    probe_rng = torch.Generator().manual_seed(240613)
    probe = torch.randperm(len(train[0]), generator=probe_rng)[:config["train_probe_size"]]
    index_path = directory / "checkpoint-index.json"
    index = read_json(index_path) if index_path.exists() else {"checkpoints": {}}
    step, best_step, best_loss = 0, None, float("inf")
    history = []
    train_seconds = 0.0
    if "latest" in index:
        latest = index["checkpoints"][str(index["latest"])]
        path = directory / latest["path"]
        if sha256(path) != latest["sha256"]:
            raise RuntimeError(f"Damaged checkpoint {path}")
        packet = torch.load(path, map_location="cpu", weights_only=True)
        if packet["manifest_hash"] != manifest_hash or packet["spec"] != spec:
            raise RuntimeError(f"Checkpoint provenance differs at {path}")
        model.load_state_dict(packet["model"])
        optimizer.load_state_dict(packet["optimizer"])
        sampler.load_state_dict(packet["sampler"])
        step, best_step, best_loss = packet["step"], packet["best_step"], packet["best_loss"]
        history, train_seconds = packet["history"], packet["train_seconds"]

    start = step + 1 if history else 0
    for step in range(start, config["updates"] + 1):
        if step:
            tick = perf_counter()
            ids = sampler.batch(config["batch_size"])
            batch_loss = update(model, optimizer, train[0][ids], train[1][ids])
            train_seconds += perf_counter() - tick
        milestone = step in config["checkpoints"]
        if not milestone and step % config["evaluation_interval"] and step != config["updates"]:
            continue
        tick = perf_counter()
        val = evaluate(model, validation, config["batch_size"])
        observed_train = evaluate(model, train, config["batch_size"], None if milestone else probe)
        diagnostics = stability(model, train[0][probe])
        history.append(dict(step=step, validation=val, train=observed_train, full_train=milestone,
                            diagnostics=diagnostics, train_seconds=train_seconds,
                            eval_seconds=perf_counter() - tick, examples=step * config["batch_size"],
                            last_batch_loss=batch_loss if step else None))
        improved = val["loss"] < best_loss
        if improved:
            best_step, best_loss = step, val["loss"]
        if milestone or improved or step % 1000 == 0 or step == config["updates"]:
            path = directory / f"step-{step:06d}.pt"
            packet = dict(format_version=1, step=step, model=model.state_dict(),
                          optimizer=optimizer.state_dict(), sampler=sampler.state_dict(),
                          manifest_hash=manifest_hash, spec=spec, backend=manifest["backend"],
                          data_hashes={name: task_splits[name]["hash"] for name in ("train", "validation")},
                          source=manifest["source"], config=config,
                          best_step=best_step, best_loss=best_loss, history=history,
                          train_seconds=train_seconds)
            with atomic(path, "wb") as stream:
                torch.save(packet, stream)
            index["checkpoints"][str(step)] = dict(path=path.name, sha256=sha256(path),
                                                  bytes=path.stat().st_size, milestone=milestone,
                                                  best_when_saved=improved)
            index.update(latest=step, best=best_step, manifest_hash=manifest_hash)
            write_json(index_path, index)
        write_json(directory / "learning.json", history)
    if step != config["updates"] or index["latest"] != step:
        raise RuntimeError("Missing terminal checkpoint")
    result = dict(spec=spec, terminal=history[-1], selected=next(
        row for row in history if row["step"] == best_step), manifest_hash=manifest_hash,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, cost=cost_proxy(spec))
    write_json(directory / "complete.json", result)
    return result
