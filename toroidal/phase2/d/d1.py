"""D1 learned-latent image diffusion on MNIST and Fashion-MNIST.

One pipeline = (dataset, geometry, seed): a group-valued autoencoder (20k updates, frozen),
cached codes with train-only Euclidean standardization, and a score model (30k updates)
with validation KID at fixed milestones. Every stage resumes from atomic, hashed packets.
Held-out test data stays locked (see data.Dataset).
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import kernels as K
from .autoencoder import build_autoencoder, count
from .data import SPLIT_ENTROPY, Dataset
from .diffusion import SCHEDULE, Diffusion
from .evaluator import (GATES, FeatureSpace, Classifier, calibration, evaluator_seed, kid, train_classifier)
from .groups import F64, ProductGroup
from .protocol import (REPO, code_commit, deterministic, environment, file_hash, now, read_json, save_atomic,
                       source_hashes, stable_hash, torch_seed, write_json)
from .score import ScoreMLP, initialize_layers


CONFIG = REPO / "configs/phase2/d/d1.json"
FORMAT = "phase2d-d1-packet-v1"
STREAMS = ("ae_init", "ae_batches", "score_init", "score_batches", "time", "corruption",
           "validation_bank", "validation_generation", "test_generation")
TRAINING_SOURCES = ("groups.py", "kernels.py", "diffusion.py", "score.py", "autoencoder.py", "data.py",
                    "evaluator.py", "d1.py", "protocol.py")
UNIFORM_SLOTS = 4  # fixed per-example uniform draws so all arms consume the corruption stream alike
TIME_BINS = 8


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------

def cell_streams(config, seed_index, dataset):
    """Named streams for one dataset/seed cell, shared by all geometries (paired arms)."""
    child = np.random.SeedSequence(config["seed_entropy"]).spawn(config["seeds"] + 1)[seed_index]
    per_dataset = child.spawn(len(config["datasets"]))[config["datasets"].index(dataset)]
    sequences = dict(zip(STREAMS, per_dataset.spawn(len(STREAMS))))
    return sequences, {name: torch_seed(seq) for name, seq in sequences.items()}


def generator(seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


class EpochStream:
    """Deterministic shuffled epochs without replacement; the last partial batch is dropped."""

    def __init__(self, n, batch, seed):
        self.n, self.batch = n, batch
        self.g = generator(seed)
        self.order = torch.randperm(n, generator=self.g)
        self.cursor, self.epoch = 0, 0

    def next(self):
        if self.cursor + self.batch > self.n:
            self.order = torch.randperm(self.n, generator=self.g)
            self.cursor, self.epoch = 0, self.epoch + 1
        idx = self.order[self.cursor:self.cursor + self.batch]
        self.cursor += self.batch
        return idx

    def state(self):
        return {"generator": self.g.get_state(), "order": self.order.clone(), "cursor": self.cursor,
                "epoch": self.epoch}

    def load(self, s):
        self.g.set_state(s["generator"])
        self.order, self.cursor, self.epoch = s["order"].clone(), s["cursor"], s["epoch"]


def validation_kid_indices(dataset, size):
    """Fixed subset of validation images for validation KID, shared by all runs of a dataset."""
    seq = np.random.SeedSequence(SPLIT_ENTROPY, spawn_key=(200 + ["mnist", "fashion-mnist"].index(dataset),))
    return np.sort(np.random.default_rng(seq).permutation(5000)[:size])


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

def train_evaluator(root, config, dataset, device, log=print):
    deterministic(device)
    torch.use_deterministic_algorithms(True, warn_only=True)  # max-pool backward has no deterministic CUDA kernel
    data = Dataset(dataset)
    x, y = (torch.from_numpy(a).to(device) for a in data.split("train"))
    xv, yv = (torch.from_numpy(a).to(device) for a in data.split("validation"))
    seed = evaluator_seed(config["datasets"].index(dataset))
    steps = config["evaluator"]["steps"]
    model, info = train_classifier(x, y, xv, yv, seed, steps=steps, every=config["evaluator"]["validate_every"], log=log)
    extended = False
    if info["validation_accuracy"] < GATES[dataset]:
        log(f"{dataset} evaluator below gate at {steps} updates; running the predeclared 20k-update extension")
        steps = config["evaluator"]["extension_steps"]
        model, info = train_classifier(x, y, xv, yv, seed, steps=steps, every=config["evaluator"]["validate_every"], log=log)
        extended = True
    space = FeatureSpace(model, x)
    folder = Path(root) / "evaluator"
    folder.mkdir(parents=True, exist_ok=True)
    packet = {"state": {k: v.cpu() for k, v in model.state_dict().items()}, "mean": space.mean.cpu(),
              "sd": space.sd.cpu(), "dataset": dataset, "seed": seed, "steps": steps, "info": info}
    digest = save_atomic(packet, folder / f"{dataset}.pt")
    record = {"dataset": dataset, "seed": seed, "steps": steps, "extended": extended,
              "selected_step": info["selected_step"], "validation_accuracy": info["validation_accuracy"],
              "gate": GATES[dataset], "passed": info["validation_accuracy"] >= GATES[dataset],
              "calibration_validation": calibration(model, xv, yv), "floored_feature_sd": space.floored,
              "feature_norm_mean": float(space(xv).norm(dim=-1).mean()), "sha256": digest,
              "history": info["history"], "source_revision": code_commit(), "created_utc": now()}
    write_json(folder / f"{dataset}.json", record)
    return record


def load_evaluator(root, dataset, device, expected_hash=None):
    path = Path(root) / "evaluator" / f"{dataset}.pt"
    if expected_hash is not None and file_hash(path) != expected_hash:
        raise ValueError("Evaluator weights differ from the frozen hash")
    packet = torch.load(path, map_location="cpu", weights_only=False)
    model = Classifier()
    model.load_state_dict(packet["state"])
    model = model.to(device).eval()
    space = FeatureSpace.__new__(FeatureSpace)
    space.model, space.mean, space.sd = model, packet["mean"].to(device), packet["sd"].to(device)
    space.floored = None
    return space


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class Pipeline:
    def __init__(self, root, config, dataset, geometry, seed_index, device, overrides=None):
        self.root, self.config = Path(root), config
        self.dataset, self.geometry, self.seed = dataset, geometry, seed_index
        self.device = torch.device(device)
        self.overrides = overrides or {}
        self.id = f"{dataset}-{geometry}-s{seed_index}"
        self.dir = self.root / "runs" / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sequences, self.seeds = cell_streams(config, seed_index, dataset)
        self.group = ProductGroup(geometry)
        self.status_path = self.dir / "status.json"
        self.status = read_json(self.status_path) if self.status_path.exists() else {
            "id": self.id, "dataset": dataset, "geometry": geometry, "seed": seed_index, "stage": "new",
            "stream_seeds": self.seeds, "timings": {}, "failures": []}

    def save_status(self, **changes):
        self.status.update(changes, updated_utc=now())
        write_json(self.status_path, self.status)

    def steps(self, stage):
        return self.overrides.get(f"{stage}_steps", self.config[stage]["steps"])

    def milestones(self, stage):
        steps = self.steps(stage)
        return sorted({m for m in self.config[stage]["milestones"] if m <= steps} | {0, steps})

    def index(self, name, digest, step):
        with (self.dir / "index.jsonl").open("a") as f:
            f.write(json.dumps({"file": name, "sha256": digest, "step": step, "utc": now()}) + "\n")

    def save(self, packet, name):
        digest = save_atomic(packet, self.dir / name)
        self.index(name, digest, packet.get("step"))
        return digest

    # -- autoencoder --------------------------------------------------------
    def build_ae(self):
        cfg = self.config["autoencoder"]
        model = build_autoencoder(self.geometry, self.seeds["ae_init"], channels=tuple(cfg["channels"]),
                                  hidden=cfg["hidden"], decoder_hidden=cfg["decoder_hidden"][self.geometry])
        return model.to(self.device)

    def ae_validation(self, model, xv):
        model.eval()
        with torch.no_grad():
            rec = torch.cat([model(xv[i:i + 1000]) for i in range(0, xv.shape[0], 1000)])
        model.train()
        mse = float(((rec - xv) ** 2).mean())
        per_image = ((rec - xv) ** 2).flatten(1).mean(1)
        return {"mse": mse, "l1": float((rec - xv).abs().mean()), "psnr_aggregate_db": 10 * math.log10(1.0 / mse),
                "psnr_mean_per_image_db": float((10 * torch.log10(1.0 / per_image.clamp_min(1e-12))).mean())}

    def train_autoencoder(self, data, log):
        cfg = self.config["autoencoder"]
        steps, milestones = self.steps("autoencoder"), self.milestones("autoencoder")
        terminal = self.dir / f"ae-{steps:06d}.pt"
        if terminal.exists():
            return torch.load(terminal, map_location="cpu", weights_only=False)
        x = torch.from_numpy(data.split("train")[0]).to(self.device)
        xv = torch.from_numpy(data.split("validation")[0]).to(self.device)
        model = self.build_ae()
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
                                     eps=cfg["eps"], weight_decay=cfg["weight_decay"])
        stream = EpochStream(x.shape[0], cfg["batch_size"], self.seeds["ae_batches"])
        start, history, best = 0, [], None
        packets = sorted(self.dir.glob("ae-0*.pt"))
        if packets:
            p = torch.load(packets[-1], map_location="cpu", weights_only=False)
            model.load_state_dict(p["model"]); optimizer.load_state_dict(p["optimizer"]); stream.load(p["stream"])
            start, history, best = p["step"], p["history"], p["best"]
            log(f"{self.id} autoencoder resumed at {start}")
        began = time.perf_counter()

        def packet(step):
            return {"format": FORMAT, "kind": "autoencoder", "id": self.id, "step": step,
                    "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(), "stream": stream.state(), "history": history,
                    "best": best, "config_hash": stable_hash(self.config), "overrides": self.overrides,
                    "stream_seeds": self.seeds, "source_revision": code_commit(), "created_utc": now()}

        def validate(step):
            nonlocal best
            row = {"step": step, **self.ae_validation(model, xv), "elapsed_seconds": time.perf_counter() - began}
            history.append(row)
            if best is None or row["mse"] < best["mse"]:
                best = {"step": step, "mse": row["mse"]}
                self.save(packet(step), "ae-best.pt")
            return row

        if start == 0:
            validate(0)
            self.save(packet(0), "ae-000000.pt")
        model.train()
        for step in range(start + 1, steps + 1):
            idx = stream.next().to(self.device)
            batch = x[idx]
            loss = ((model(batch) - batch) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % cfg["validate_every"] == 0 or step in milestones:
                if not math.isfinite(float(loss)):
                    raise FloatingPointError(f"Nonfinite autoencoder loss at {step}")
                row = validate(step)
                if step in milestones:
                    self.save(packet(step), f"ae-{step:06d}.pt")
                log(f"{self.id} ae step={step} val_mse={row['mse']:.5f} psnr={row['psnr_aggregate_db']:.2f}")
        self.status["timings"]["autoencoder_seconds"] = time.perf_counter() - began
        return torch.load(terminal, map_location="cpu", weights_only=False)

    # -- codes --------------------------------------------------------------
    def encode(self, ae_packet, data):
        path = self.dir / "codes.pt"
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=False)
        model = self.build_ae()
        model.load_state_dict(ae_packet["model"])
        model.eval()
        out = {}
        for split in ("train", "validation"):
            x = torch.from_numpy(data.split(split)[0]).to(self.device)
            with torch.no_grad():
                g = torch.cat([model.encode(x[i:i + 2000]).double() for i in range(0, x.shape[0], 2000)])
            out[split] = canonical(self.group, g)
        # Train-only Euclidean standardization; compact factors are not rescaled.
        mask = euclidean_mask(self.group).to(self.device)
        mean = torch.zeros(self.group.storage_dim, dtype=F64, device=self.device)
        sd = torch.ones(self.group.storage_dim, dtype=F64, device=self.device)
        raw_sd = out["train"].std(0, unbiased=False)
        mean[mask] = out["train"][:, mask].mean(0)
        sd[mask] = raw_sd[mask].clamp_min(self.config["euclidean_standardization"]["sd_floor"])
        floored = int(((raw_sd < self.config["euclidean_standardization"]["sd_floor"]) & mask).sum())
        standardized = {k: torch.where(mask, (v - mean) / sd, v) for k, v in out.items()}
        diffusion = Diffusion(self.group, device=self.device)
        prior = {"compact": diffusion.prior_bounds()}
        r = int(mask.sum())
        if r:
            for split, codes in standardized.items():
                kl = K.ou_conditional_kl(codes[:, mask], torch.tensor(1.0, dtype=F64, device=self.device),
                                         SCHEDULE.ou_rate) / r
                prior[f"ou_kl_per_dim_{split}"] = {"mean": float(kl.mean()), "max": float(kl.max())}
        packet = {"format": FORMAT, "kind": "codes", "id": self.id, "ae_sha256": file_hash(
                      self.dir / f"ae-{self.steps('autoencoder'):06d}.pt"),
                  "train": standardized["train"].cpu(), "validation": standardized["validation"].cpu(),
                  "mean": mean.cpu(), "sd": sd.cpu(), "euclidean_mask": mask.cpu(), "floored_coordinates": floored,
                  "prior": prior, "created_utc": now()}
        self.save(packet, "codes.pt")
        return packet

    def unstandardize(self, codes, g):
        mask = codes["euclidean_mask"].to(g.device)
        return torch.where(mask, g * codes["sd"].to(g.device) + codes["mean"].to(g.device), g)

    # -- score --------------------------------------------------------------
    def build_score(self):
        cfg = self.config["score"]
        model = ScoreMLP(self.group.feature_dim, self.group.intrinsic_dim, cfg["width"][self.geometry], cfg["blocks"])
        return initialize_layers(model, self.seeds["score_init"]).to(self.device)

    def validation_bank(self, diffusion, codes):
        g = generator(self.seeds["validation_bank"])
        g0 = codes["validation"].to(self.device)
        n = g0.shape[0]
        index = torch.randint(0, SCHEDULE.steps + 1, (n,), generator=g).to(self.device)
        normals, uniforms = diffusion.draw_noise(n, g, uniform_slots=UNIFORM_SLOTS)
        gu, target, u = diffusion.forward(g0, index, normals, uniforms)
        return {"gu": gu, "target": target, "u": u, "index": index}

    def score_validation(self, model, bank):
        model.eval()
        with torch.no_grad():
            out = torch.cat([model(self.group.features(bank["gu"][i:i + 2500]).float(),
                                   bank["u"][i:i + 2500].float()).double()
                             for i in range(0, bank["gu"].shape[0], 2500)])
        model.train()
        err = (out - bank["target"]) ** 2
        kinds = np.array(self.group.kinds())
        row = {"validation_dsm": float(err.sum(-1).mean() / self.group.intrinsic_dim)}
        for kind in sorted(set(kinds)):
            cols = torch.from_numpy(np.flatnonzero(kinds == kind)).to(err.device)
            row[f"validation_dsm_{kind}"] = float(err[:, cols].mean())
        bins = torch.clamp(bank["index"] * TIME_BINS // (SCHEDULE.steps + 1), max=TIME_BINS - 1)
        row["validation_dsm_by_time_bin"] = [float(err[bins == b].mean()) if bool((bins == b).any()) else None
                                             for b in range(TIME_BINS)]
        return row

    def sampler(self, model, diffusion):
        def score(g, u):
            uu = torch.full((g.shape[0],), u, dtype=F64, device=g.device)
            with torch.no_grad():
                out = model(self.group.features(g).float(), uu.float()).double()
            return out / diffusion.sqrt_weights(uu)
        return score

    def generate_images(self, ae, codes, model, diffusion, n, nfe, seed, chunk=2048):
        """Generate n images: reverse SDE from the prior on the nfe grid, unstandardize and decode."""
        g = generator(seed)
        images, corrections, latents = [], 0.0, []
        for start in range(0, n, chunk):
            size = min(chunk, n - start)
            z, c = diffusion.sample(self.sampler(model, diffusion), size, nfe, g)
            corrections = max(corrections, c)
            raw = self.unstandardize(codes, z)
            latents.append(raw)
            with torch.no_grad():
                images.append(ae.decode(raw))
        return torch.cat(images), torch.cat(latents), corrections

    def train_score(self, ae_packet, codes, data, space, log):
        cfg = self.config["score"]
        steps, milestones = self.steps("score"), self.milestones("score")
        kid_steps = [s for s in self.overrides.get("kid_milestones", cfg["kid_milestones"]) if s <= steps]
        terminal = self.dir / f"score-{steps:06d}.pt"
        if terminal.exists():
            return torch.load(terminal, map_location="cpu", weights_only=False)
        diffusion = Diffusion(self.group, device=self.device)
        ae = self.build_ae()
        ae.load_state_dict(ae_packet["model"])
        ae.eval()
        train_codes = codes["train"].to(self.device)
        bank = self.validation_bank(diffusion, codes)
        vkid = self.config["validation_kid"]
        xv = torch.from_numpy(data.split("validation")[0]).to(self.device)
        real = space(xv[torch.from_numpy(validation_kid_indices(self.dataset, vkid["generated"])).to(self.device)])
        model = self.build_score()
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
                                     eps=cfg["eps"], weight_decay=cfg["weight_decay"])
        stream = EpochStream(train_codes.shape[0], cfg["batch_size"], self.seeds["score_batches"])
        times, noise = generator(self.seeds["time"]), generator(self.seeds["corruption"])
        start, history, kid_history = 0, [], []
        packets = sorted(self.dir.glob("score-0*.pt"))
        if packets:
            p = torch.load(packets[-1], map_location="cpu", weights_only=False)
            model.load_state_dict(p["model"]); optimizer.load_state_dict(p["optimizer"]); stream.load(p["stream"])
            times.set_state(p["time_generator"]); noise.set_state(p["corruption_generator"])
            start, history, kid_history = p["step"], p["history"], p["kid_history"]
            log(f"{self.id} score resumed at {start}")
        began = time.perf_counter()
        running, counted = 0.0, 0

        def packet(step):
            return {"format": FORMAT, "kind": "score", "id": self.id, "step": step,
                    "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(), "stream": stream.state(),
                    "time_generator": times.get_state(), "corruption_generator": noise.get_state(),
                    "history": history, "kid_history": kid_history, "codes_sha256": file_hash(self.dir / "codes.pt"),
                    "ae_sha256": codes["ae_sha256"], "config_hash": stable_hash(self.config),
                    "overrides": self.overrides, "schedule": SCHEDULE.describe(),
                    "su2_table": diffusion.table.metadata() if diffusion.table is not None else None,
                    "stream_seeds": self.seeds, "source_revision": code_commit(), "created_utc": now()}

        def log_row(step):
            row = {"step": step, "train_dsm_interval": running / counted if counted else None,
                   **self.score_validation(model, bank), "elapsed_seconds": time.perf_counter() - began}
            if self.device.type == "cuda":
                row["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            history.append(row)
            return row

        def validation_kid(step):
            t0 = time.perf_counter()
            images, _, correction = self.generate_images(ae, codes, model, diffusion, vkid["generated"], vkid["nfe"],
                                                         self.seeds["validation_generation"])
            fake = space(images)
            value, blocks = kid(real, fake, vkid["blocks"], vkid["block_size"])
            outliers = feature_outliers(space, fake)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            entry = {"step": step, "kid": value, "blocks": blocks, "quaternion_correction_max": correction,
                     "feature_outliers": outliers,
                     "seconds": time.perf_counter() - t0}
            kid_history.append(entry)
            return entry

        if start == 0:
            log_row(0)
            self.save(packet(0), "score-000000.pt")
        model.train()
        for step in range(start + 1, steps + 1):
            idx = stream.next().to(self.device)
            index = torch.randint(0, SCHEDULE.steps + 1, (cfg["batch_size"],), generator=times).to(self.device)
            normals, uniforms = diffusion.draw_noise(cfg["batch_size"], noise, uniform_slots=UNIFORM_SLOTS)
            gu, target, u = diffusion.forward(train_codes[idx], index, normals, uniforms)
            out = model(self.group.features(gu).float(), u.float())
            loss = ((out - target.float()) ** 2).sum(-1).mean() / self.group.intrinsic_dim
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 100 == 0:
                value = float(loss)
                if not math.isfinite(value):
                    raise FloatingPointError(f"Nonfinite DSM loss at {step}")
                running, counted = running + value, counted + 1
            if step % cfg["log_every"] == 0 or step in milestones:
                row = log_row(step)
                running, counted = 0.0, 0
                message = f"{self.id} score step={step} val_dsm={row['validation_dsm']:.4f}"
                if step in kid_steps:
                    message += f" val_kid={validation_kid(step)['kid']:.5f}"
                if step in milestones:
                    self.save(packet(step), f"score-{step:06d}.pt")
                log(message)
        self.status["timings"]["score_seconds"] = time.perf_counter() - began
        return torch.load(terminal, map_location="cpu", weights_only=False)

    # -- whole pipeline -----------------------------------------------------
    def run(self, space, log=print):
        deterministic(self.device)
        try:
            data = Dataset(self.dataset)
            self.save_status(stage="autoencoder")
            ae_packet = self.train_autoencoder(data, log)
            self.save_status(stage="codes", autoencoder_best=ae_packet["best"],
                             autoencoder_terminal=ae_packet["history"][-1])
            codes = self.encode(ae_packet, data)
            self.save_status(stage="score", codes={"floored_coordinates": codes["floored_coordinates"],
                                                   "prior": codes["prior"]})
            score_packet = self.train_score(ae_packet, codes, data, space, log)
            kids = score_packet["kid_history"]
            selected = min(kids, key=lambda e: (e["kid"], e["step"]))["step"] if kids else None
            self.save_status(stage="complete", validation_kid=kids, validation_selected_step=selected,
                             score_terminal=score_packet["history"][-1],
                             parameters={"encoder": count(self.build_ae().encoder),
                                         "decoder": count(self.build_ae().decoder),
                                         "score": count(self.build_score())})
        except Exception as error:  # recorded, never silently retried
            self.status["failures"].append({"utc": now(), "stage": self.status["stage"], "error": repr(error)})
            self.save_status(stage="failed")
            raise


def feature_outliers(space, features, threshold=10.0):
    """Generated-feature magnitudes, overall and in dimensions whose training SD hit the floor."""
    floored = space.sd <= 1e-3 + 1e-12
    absolute = features.abs()
    row = {"mean_norm": float(features.norm(dim=-1).mean()), "max_abs": float(absolute.max()),
           "images_any_abs_over_threshold": int((absolute > threshold).any(-1).sum()), "threshold": threshold,
           "floored_dimensions": int(floored.sum())}
    if bool(floored.any()):
        row["floored_max_abs"] = float(absolute[:, floored].max())
        row["images_floored_over_threshold"] = int((absolute[:, floored] > threshold).any(-1).sum())
    return row


def canonical(group, g):
    """Canonical storage: torus phases in [0, 1), unit quaternions in FP64."""
    parts = []
    for f, a in zip(group.factors, group.split(g)):
        if f.kind == "T":
            parts.append(torch.remainder(a, 1.0))
        elif f.kind == "Q":
            q = group.quaternions(a)
            parts.append(group.flat(q / q.norm(dim=-1, keepdim=True)))
        else:
            parts.append(a)
    return torch.cat(parts, -1)


def euclidean_mask(group):
    mask = []
    for f in group.factors:
        mask.extend([f.kind == "R"] * f.storage)
    return torch.tensor(mask)


# ---------------------------------------------------------------------------
# Pilot, freeze and plan
# ---------------------------------------------------------------------------

PILOT_OVERRIDES = {"autoencoder_steps": 500, "score_steps": 1000, "kid_milestones": [1000]}


def pilot(root, config, dataset, geometry, device, log=print):
    """Train/validation-only pilot on the independent pilot seed, plus a timed 128-step generation."""
    space = load_evaluator(root, dataset, device)
    overrides = {**PILOT_OVERRIDES, "autoencoder_steps": config["pilot"]["autoencoder_steps"],
                 "score_steps": config["pilot"]["score_steps"]}
    p = Pipeline(Path(root) / "pilot", config, dataset, geometry, config["pilot_seed_index"], device, overrides)
    started = time.perf_counter()
    p.run(space, log)
    total = time.perf_counter() - started
    ae_packet = torch.load(p.dir / f"ae-{overrides['autoencoder_steps']:06d}.pt", map_location="cpu", weights_only=False)
    score_packet = torch.load(p.dir / f"score-{overrides['score_steps']:06d}.pt", map_location="cpu", weights_only=False)
    codes = torch.load(p.dir / "codes.pt", map_location="cpu", weights_only=False)
    diffusion = Diffusion(p.group, device=device)
    ae = p.build_ae(); ae.load_state_dict(ae_packet["model"]); ae.eval()
    model = p.build_score(); model.load_state_dict(score_packet["model"]); model.eval()
    n, nfe = config["pilot"]["generation_samples"], config["pilot"]["nfe"]
    p.generate_images(ae, codes, model, diffusion, 32, nfe, 1)              # warm-up
    if p.device.type == "cuda":
        torch.cuda.synchronize(p.device)
    t0 = time.perf_counter()
    p.generate_images(ae, codes, model, diffusion, n, nfe, 2)
    if p.device.type == "cuda":
        torch.cuda.synchronize(p.device)
    generation = time.perf_counter() - t0
    timings = p.status["timings"]
    result = {"dataset": dataset, "geometry": geometry, "pilot_wall_seconds": total,
              "autoencoder_seconds": timings.get("autoencoder_seconds"), "score_seconds": timings.get("score_seconds"),
              "autoencoder_steps": overrides["autoencoder_steps"], "score_steps": overrides["score_steps"],
              "generation_seconds_256x128": generation,
              "validation_kid": score_packet["kid_history"], "autoencoder_validation": ae_packet["history"][-1],
              "score_validation": score_packet["history"][-1], "prior": codes["prior"],
              "floored_coordinates": codes["floored_coordinates"],
              "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(p.device) if p.device.type == "cuda" else None}
    write_json(Path(root) / "pilot" / f"{dataset}-{geometry}.json", result)
    return result


def plan(config):
    return [{"dataset": d, "geometry": g, "seed": s, "id": f"{d}-{g}-s{s}"}
            for s in range(config["seeds"]) for d in config["datasets"] for g in config["geometries"]]


def freeze(root, config, device, pilot_summary):
    root = Path(root)
    if (root / "manifest.json").exists():
        raise ValueError("D1 is already frozen")
    evaluators = {d: read_json(root / "evaluator" / f"{d}.json") for d in config["datasets"]}
    if not all(e["passed"] for e in evaluators.values()):
        raise ValueError("An evaluator failed its gate; main evaluation is blocked")
    datasets = {d: Dataset(d).describe() for d in config["datasets"]}
    widths = {}
    for g in config["geometries"]:
        group = ProductGroup(g)
        ae = build_autoencoder(g, 0, decoder_hidden=config["autoencoder"]["decoder_hidden"][g])
        score = ScoreMLP(group.feature_dim, group.intrinsic_dim, config["score"]["width"][g], config["score"]["blocks"])
        widths[g] = {**group.describe(), "encoder_parameters": count(ae.encoder), "decoder_parameters": count(ae.decoder),
                     "score_width": config["score"]["width"][g], "score_parameters": count(score),
                     "prior_bounds": Diffusion(g).prior_bounds()}
    grid = plan(config)
    seeds = {f"s{s}-{d}": cell_streams(config, s, d)[1] for s in range(config["seeds"]) for d in config["datasets"]}
    body = {"stage": "D1", "config": config, "config_hash": stable_hash(config), "plan": grid,
            "plan_hash": stable_hash(grid), "stream_seeds": seeds, "datasets": datasets,
            "evaluators": {d: {k: e[k] for k in ("sha256", "validation_accuracy", "selected_step", "steps", "passed")}
                           for d, e in evaluators.items()},
            "architecture": widths, "pilot": pilot_summary, "schedule": SCHEDULE.describe(),
            "source_revision": code_commit(), "sources": source_hashes(), "training_sources": training_sources(),
            "device": str(device),
            "environment": environment(torch.device(device)), "freeze_utc": now()}
    frozen = {**body, "freeze_id": stable_hash(body)}
    write_json(root / "manifest.json", frozen)
    return frozen


def training_sources():
    """Hashes of the modules on the D1 training path (evaluation and report code are hashed separately)."""
    package = Path(__file__).parent
    return {f"toroidal/phase2/d/{name}": file_hash(package / name) for name in TRAINING_SOURCES}


def run_frozen(root, dataset, geometry, seed, device, log=print):
    root = Path(root)
    frozen = read_json(root / "manifest.json")
    body = {k: v for k, v in frozen.items() if k != "freeze_id"}
    if stable_hash(body) != frozen["freeze_id"] or training_sources() != frozen["training_sources"]:
        raise ValueError("Frozen D1 manifest or sources have changed")
    config = frozen["config"]
    if not any(r["dataset"] == dataset and r["geometry"] == geometry and r["seed"] == seed for r in frozen["plan"]):
        raise ValueError("Run is not in the frozen plan")
    space = load_evaluator(root, dataset, device, frozen["evaluators"][dataset]["sha256"])
    Pipeline(root, config, dataset, geometry, seed, device).run(space, log)
