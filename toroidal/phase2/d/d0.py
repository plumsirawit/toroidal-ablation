"""D0 synthetic-distribution gate: training, exact resume, oracle and learned sampling, gate."""

import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .diffusion import SCHEDULE, Diffusion
from .metrics import median_bandwidth, mmd2_unbiased, moment_comparison
from .protocol import (FORMAT, REPO, code_commit, deterministic, environment, file_hash, generator_from, now,
                       read_json, save_atomic, seed_tree, source_hashes, stable_hash, stream_generators,
                       write_json)
from .score import build_score, parameter_count
from .synthetic import Mixture, describe


CONFIG = REPO / "configs/phase2/d/d0.json"
GEOMETRY_INDEX = {"R3": 0, "T3": 1, "Q3": 2}


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def run_id(geometry, seed):
    return f"{geometry}-s{seed}"


class Context:
    """Everything a D0 run needs, built deterministically from the config and seed index."""

    def __init__(self, config, geometry, seed, device):
        self.config = config
        self.geometry = geometry
        self.seed = seed
        self.device = torch.device(device)
        self.mixture = Mixture(geometry, device=self.device)
        self.diffusion = Diffusion(geometry, device=self.device)
        self.group = self.diffusion.group
        children, self.evaluation_child = seed_tree(config["seed_entropy"], config["seeds"])
        self.seed_child = children[seed]
        self.generators, self.stream_seeds = stream_generators(self.seed_child)
        self.model = build_score(self.group, config["width"], config["blocks"], self.generators["init"]).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config["learning_rate"],
                                          betas=tuple(config["adam_betas"]), eps=config["adam_eps"],
                                          weight_decay=config["weight_decay"])

    def generation_generator(self, nfe):
        """Separate generator per evaluation, derived from this seed's generation stream."""
        sequence = np.random.SeedSequence(self.stream_seeds["generation"], spawn_key=(int(nfe),))
        return generator_from(sequence)

    def scaled_output_to_score(self, output, u):
        return output.double() / self.diffusion.sqrt_weights(u)

    def learned_score(self, g, u):
        uu = torch.full((g.shape[0],), u, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            out = self.model(self.group.features(g).float(), uu.float())
        return self.scaled_output_to_score(out, uu)

    def oracle_score(self, g, u):
        return self.mixture.score(g, u)


def training_step(ctx):
    cfg, gens = ctx.config, ctx.generators
    batch = cfg["batch_size"]
    x0 = ctx.mixture.sample(batch, gens["data"])
    index = torch.randint(0, SCHEDULE.steps + 1, (batch,), generator=gens["time"]).to(ctx.device)
    normals, uniforms = ctx.diffusion.draw_noise(batch, gens["corruption"])
    gu, target, u = ctx.diffusion.forward(x0, index, normals, uniforms)
    output = ctx.model(ctx.group.features(gu).float(), u.float())
    loss = ((output - target.float()) ** 2).sum(-1).mean() / ctx.group.intrinsic_dim
    ctx.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    ctx.optimizer.step()
    return loss.detach()


# ---------------------------------------------------------------------------
# Evaluation banks (shared by all seeds of a geometry; never used for gradients)
# ---------------------------------------------------------------------------

class Banks:
    def __init__(self, ctx):
        size = ctx.config["evaluation_bank"]
        names = ("validation", "reference_a", "reference_b", "bandwidth", "oracle")
        children = ctx.evaluation_child.spawn(3)[GEOMETRY_INDEX[ctx.geometry]].spawn(len(names))
        self.streams = dict(zip(names, children))
        g = generator_from(self.streams["validation"])
        x0 = ctx.mixture.sample(size, g)
        index = torch.randint(0, SCHEDULE.steps + 1, (size,), generator=g).to(ctx.device)
        normals, uniforms = ctx.diffusion.draw_noise(size, g)
        self.gu, self.target, self.u = ctx.diffusion.forward(x0, index, normals, uniforms)
        # exact scaled marginal score at the corrupted points
        marginal = torch.empty_like(self.target)
        for j in torch.unique(index).tolist():
            mask = index == j
            marginal[mask] = ctx.mixture.score(self.gu[mask], float(ctx.diffusion.u[j]))
        self.marginal = ctx.diffusion.sqrt_weights(self.u) * marginal
        eps = SCHEDULE.epsilon
        self.reference_a = ctx.mixture.sample(size, generator_from(self.streams["reference_a"]), u=eps)
        self.reference_b = ctx.mixture.sample(size, generator_from(self.streams["reference_b"]), u=eps)
        data = ctx.mixture.sample(ctx.config["bandwidth_reference"], generator_from(self.streams["bandwidth"]))
        median = median_bandwidth(ctx.group.features(data), ctx.config["bandwidth_reference"])
        self.bandwidths = [0.5 * median, median, 2.0 * median]
        self.ctx = ctx

    def oracle_generator(self, nfe, start):
        sequence = self.streams["oracle"].spawn(8)[{128: 0, 256: 1, 512: 2}[nfe] + (3 if start else 0)]
        return generator_from(sequence)

    def score_errors(self, model, group):
        with torch.no_grad():
            out = torch.cat([model(group.features(self.gu[i:i + 4096]).float(), self.u[i:i + 4096].float()).double()
                             for i in range(0, self.gu.shape[0], 4096)])
        d = group.intrinsic_dim
        return {"validation_dsm": float(((out - self.target) ** 2).sum(-1).mean() / d),
                "scaled_marginal_mse": float(((out - self.marginal) ** 2).sum(-1).mean() / d),
                "zero_marginal_mse": float((self.marginal ** 2).sum(-1).mean() / d)}

    def distribution(self, sample, group):
        features = group.features(sample)
        return {"mmd2": mmd2_unbiased(features, group.features(self.reference_a), self.bandwidths),
                "moments": moment_comparison(group.unit_features(sample), group.unit_features(self.reference_a),
                                             floor=self.ctx.config["gate"]["oracle_moment_floor"])}

    def floor(self, group):
        features = group.features
        return {"mmd2_real_vs_real": mmd2_unbiased(features(self.reference_a), features(self.reference_b),
                                                   self.bandwidths),
                "moments_real_vs_real": moment_comparison(group.unit_features(self.reference_b),
                                                          group.unit_features(self.reference_a))}


# ---------------------------------------------------------------------------
# Packets and training
# ---------------------------------------------------------------------------

def packet_path(directory, step):
    return Path(directory) / f"step-{step:06d}.pt"


def snapshot(ctx, step, history, extra=None):
    return {"format": FORMAT, "run_id": run_id(ctx.geometry, ctx.seed), "geometry": ctx.geometry,
            "seed": ctx.seed, "step": step, "config_hash": stable_hash(ctx.config),
            "stream_seeds": ctx.stream_seeds, "group": ctx.group.describe(),
            "schedule": SCHEDULE.describe(),
            "su2_table": ctx.diffusion.table.metadata() if ctx.diffusion.table is not None else None,
            "model": {k: v.detach().cpu().clone() for k, v in ctx.model.state_dict().items()},
            "optimizer": ctx.optimizer.state_dict(),
            "generators": {name: g.get_state() for name, g in ctx.generators.items()},
            "history": history, "source_revision": code_commit(), "created_utc": now(), **(extra or {})}


def restore(ctx, packet):
    if packet["format"] != FORMAT or packet["config_hash"] != stable_hash(ctx.config):
        raise ValueError("Packet identity does not match this run")
    ctx.model.load_state_dict(packet["model"])
    ctx.optimizer.load_state_dict(packet["optimizer"])
    for name, state in packet["generators"].items():
        ctx.generators[name].set_state(state)
    return packet["step"], packet["history"]


def latest_packet(directory):
    packets = sorted(Path(directory).glob("step-*.pt"))
    return packets[-1] if packets else None


def train(root, config, geometry, seed, device, steps=None, milestones=None, log=print, banks=None):
    """Train or resume one D0 score model up to `steps`, saving packets at milestones."""
    steps = config["steps"] if steps is None else steps
    milestones = sorted({m for m in (config["milestones"] if milestones is None else milestones) if m <= steps} | {steps})
    directory = Path(root) / "runs" / run_id(geometry, seed)
    directory.mkdir(parents=True, exist_ok=True)
    settings = deterministic(device)
    ctx = Context(config, geometry, seed, device)
    banks = Banks(ctx) if banks is None else banks
    start, history = 0, []
    previous = latest_packet(directory)
    if previous is not None:
        start, history = restore(ctx, torch.load(previous, map_location="cpu", weights_only=False))
        log(f"{run_id(geometry, seed)} resumed at step {start}")
    if start >= steps:
        return ctx, banks, history
    index_path = directory / "index.jsonl"
    started = time.perf_counter()
    running, count = 0.0, 0

    def record(step):
        row = {"step": step, "train_dsm_interval": running / count if count else None,
               **banks.score_errors(ctx.model, ctx.group), "elapsed_seconds": time.perf_counter() - started}
        if ctx.device.type == "cuda":
            row["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(ctx.device)
        history.append(row)
        return row

    if start == 0:
        record(0)
        digest = save_atomic(snapshot(ctx, 0, history, {"backend": settings}), packet_path(directory, 0))
        with index_path.open("a") as f:
            f.write(json.dumps({"step": 0, "sha256": digest, "path": packet_path(directory, 0).name}) + "\n")
    for step in range(start + 1, steps + 1):
        loss = training_step(ctx)
        if step % 50 == 0 or step in milestones:
            value = float(loss)
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite DSM loss at step {step}")
            running += value
            count += 1
        if step % config["log_every"] == 0 or step in milestones:
            row = record(step)
            running, count = 0.0, 0
            if step in milestones:
                digest = save_atomic(snapshot(ctx, step, history, {"backend": settings}), packet_path(directory, step))
                with index_path.open("a") as f:
                    f.write(json.dumps({"step": step, "sha256": digest, "path": packet_path(directory, step).name}) + "\n")
            log(f"{run_id(geometry, seed)} step={step} val_dsm={row['validation_dsm']:.4f} "
                f"marginal_mse={row['scaled_marginal_mse']:.4f}/{row['zero_marginal_mse']:.4f}")
    return ctx, banks, history


# ---------------------------------------------------------------------------
# Evaluation and gate
# ---------------------------------------------------------------------------

def evaluate_learned(ctx, banks, nfes):
    results = {}
    for nfe in nfes:
        start = time.perf_counter()
        sample, correction = ctx.diffusion.sample(ctx.learned_score, banks.reference_a.shape[0], nfe,
                                                  ctx.generation_generator(nfe))
        if ctx.device.type == "cuda":
            torch.cuda.synchronize(ctx.device)
        seconds = time.perf_counter() - start
        ctx.group.validate(sample)
        results[str(nfe)] = {**banks.distribution(sample, ctx.group), "seconds": seconds,
                             "quaternion_correction_max": correction}
    return results


def evaluate_oracle(ctx, banks, nfes):
    results = {}
    for start_from_marginal in (False, True):
        label = "true_marginal_start" if start_from_marginal else "prior_start"
        results[label] = {}
        for nfe in nfes:
            g = banks.oracle_generator(nfe, start_from_marginal)
            size = banks.reference_a.shape[0]
            start = ctx.mixture.sample(size, g, u=1.0) if start_from_marginal else None
            sample, correction = ctx.diffusion.sample(ctx.oracle_score, size, nfe, g, start=start)
            ctx.group.validate(sample)
            results[label][str(nfe)] = {**banks.distribution(sample, ctx.group), "quaternion_correction_max": correction}
    return results


def gate(config, oracle, learned_runs):
    rules = config["gate"]
    oracle_pass = any(oracle["prior_start"][str(n)]["moments"]["passed"]
                      and oracle["prior_start"][str(n)]["mmd2"] <= rules["oracle_mmd2_max"]
                      for n in rules["oracle_nfe"])
    seeds = []
    for result in learned_runs:
        improvement = 1.0 - result["terminal"]["scaled_marginal_mse"] / result["terminal"]["zero_marginal_mse"]
        mmd = result["sampling"][str(rules["learned_nfe"])]["mmd2"]
        seeds.append({"seed": result["seed"], "score_improvement": improvement, "mmd2": mmd,
                      "passed": improvement >= rules["learned_score_improvement_min"] and mmd <= rules["learned_mmd2_max"]})
    learned_pass = sum(s["passed"] for s in seeds) >= rules["learned_seeds_required"]
    return {"oracle_passed": oracle_pass, "learned_passed": learned_pass, "seeds": seeds,
            "passed": oracle_pass and learned_pass}


def run_geometry_oracle(root, config, geometry, device):
    deterministic(device)
    ctx = Context(config, geometry, 0, device)
    banks = Banks(ctx)
    result = {"geometry": geometry, "floor": banks.floor(ctx.group), "bandwidths": banks.bandwidths,
              "oracle": evaluate_oracle(ctx, banks, config["nfe"]),
              "prior_bounds": ctx.diffusion.prior_bounds(),
              "su2_table": ctx.diffusion.table.metadata() if ctx.diffusion.table is not None else None,
              "mixture_table": ctx.mixture.table.metadata() if geometry == "Q3" else None}
    out = Path(root) / "oracle"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{geometry}.json", result)
    return result


def run_learned(root, config, geometry, seed, device, steps=None, log=print):
    ctx, banks, history = train(root, config, geometry, seed, device, steps=steps, log=log)
    terminal = banks.score_errors(ctx.model, ctx.group)
    result = {"geometry": geometry, "seed": seed, "steps": history[-1]["step"],
              "parameters": parameter_count(ctx.model), "stream_seeds": ctx.stream_seeds,
              "terminal": terminal, "sampling": evaluate_learned(ctx, banks, config["nfe"]),
              "training_seconds": history[-1]["elapsed_seconds"]}
    out = Path(root) / "learned"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{run_id(geometry, seed)}-{result['steps']}.json", result)
    with gzip.open(Path(root) / "runs" / run_id(geometry, seed) / "history.jsonl.gz", "wt") as f:
        for row in history:
            f.write(json.dumps(row) + "\n")
    return result


def manifest(root, config, device):
    body = {"stage": "D0", "config": config, "config_hash": stable_hash(config), "mixtures": describe(),
            "schedule": SCHEDULE.describe(), "source_revision": code_commit(), "sources": source_hashes(),
            "environment": environment(torch.device(device)), "created_utc": now()}
    write_json(Path(root) / "manifest.json", body)
    return body


def report(root, config, output):
    """Aggregate oracle and learned results into compact tables and the D0 gate decision."""
    import csv
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    decisions, learned_rows, oracle_rows = {}, [], []
    for geometry in config["geometries"]:
        oracle = read_json(root / "oracle" / f"{geometry}.json")
        runs = []
        for seed in range(config["seeds"]):
            path = root / "learned" / f"{run_id(geometry, seed)}-{config['steps']}.json"
            if path.exists():
                runs.append(read_json(path))
        decisions[geometry] = {**gate(config, oracle["oracle"], runs), "runs_found": len(runs),
                               "floor": oracle["floor"], "prior_bounds": oracle["prior_bounds"],
                               "bandwidths": oracle["bandwidths"]}
        for label, block in oracle["oracle"].items():
            for nfe, r in block.items():
                oracle_rows.append({"geometry": geometry, "start": label, "nfe": int(nfe), "mmd2": r["mmd2"],
                                    "moments_passed": r["moments"]["passed"],
                                    "moment_max_abs_error": r["moments"]["max_abs_error"],
                                    "moment_max_error_over_tolerance": r["moments"]["max_error_over_tolerance"]})
        for r in runs:
            for nfe, s in r["sampling"].items():
                learned_rows.append({"geometry": geometry, "seed": r["seed"], "steps": r["steps"], "nfe": int(nfe),
                                     "mmd2": s["mmd2"], "moments_passed": s["moments"]["passed"],
                                     "moment_max_abs_error": s["moments"]["max_abs_error"],
                                     "moment_max_error_over_tolerance": s["moments"]["max_error_over_tolerance"],
                                     "scaled_marginal_mse": r["terminal"]["scaled_marginal_mse"],
                                     "zero_marginal_mse": r["terminal"]["zero_marginal_mse"],
                                     "score_improvement": 1 - r["terminal"]["scaled_marginal_mse"] / r["terminal"]["zero_marginal_mse"],
                                     "validation_dsm": r["terminal"]["validation_dsm"],
                                     "sampling_seconds": s["seconds"], "training_seconds": r["training_seconds"],
                                     "parameters": r["parameters"]})
    for name, rows in (("oracle.csv", oracle_rows), ("learned.csv", learned_rows)):
        with (output / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summary = {"stage": "D0", "decisions": decisions, "manifest": read_json(root / "manifest.json")}
    write_json(output / "gate.json", summary)
    return summary


def discrimination(root, config, geometry, device):
    """Diagnostic only: discrepancy of deliberately wrong samplers, to calibrate the gate's scale.

    Not part of the gate. Uses the shared evaluation stream's oracle child (slots 6 and 7).
    """
    deterministic(device)
    ctx = Context(config, geometry, 0, device)
    banks = Banks(ctx)
    size = banks.reference_a.shape[0]
    g = generator_from(banks.streams["oracle"].spawn(8)[6])
    prior = ctx.diffusion.prior(size, g)
    flipped, _ = ctx.diffusion.sample(lambda x, u: -ctx.oracle_score(x, u), size, 256, g)
    coarse, _ = ctx.diffusion.sample(ctx.oracle_score, size, 8, generator_from(banks.streams["oracle"].spawn(8)[7]))
    result = {"geometry": geometry, "note": "diagnostic calibration of MMD^2 and moments; not a gate input",
              "prior_without_diffusion": banks.distribution(prior, ctx.group),
              "oracle_score_sign_flipped_256": banks.distribution(flipped, ctx.group),
              "oracle_8_steps": banks.distribution(coarse, ctx.group)}
    write_json(Path(root) / "oracle" / f"{geometry}-discrimination.json", result)
    return result
