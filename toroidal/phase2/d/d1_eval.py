"""D1 audit, held-out evaluation, paired statistics and validation-only controls.

Test access requires a passed audit of the complete frozen cohort. Nothing here changes
training. The primary endpoint is terminal autoencoder plus terminal score model; the
secondary endpoint is the earliest minimum validation KID checkpoint.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy import linalg, stats

from .d1 import (Pipeline, cell_streams, generator, load_evaluator, validation_kid_indices, feature_outliers,
                 UNIFORM_SLOTS, canonical)
from .data import Dataset
from .diffusion import SCHEDULE, Diffusion
from .evaluator import batched, kid
from .groups import F64, ProductGroup, qangle_axis
from .protocol import file_hash, now, read_json, write_json, save_atomic, torch_seed
from .score import ScoreMLP, initialize_layers


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def audit(root):
    root = Path(root)
    frozen = read_json(root / "manifest.json")
    config = frozen["config"]
    rows, problems = [], []
    for run in frozen["plan"]:
        folder = root / "runs" / run["id"]
        status = read_json(folder / "status.json") if (folder / "status.json").exists() else {"stage": "missing"}
        entry = {"id": run["id"], "stage": status["stage"], "failures": len(status.get("failures", []))}
        needed = [f"ae-{config['autoencoder']['steps']:06d}.pt", f"score-{config['score']['steps']:06d}.pt",
                  "codes.pt", "ae-best.pt"]
        needed += [f"score-{s:06d}.pt" for s in config["score"]["milestones"]]
        needed += [f"ae-{s:06d}.pt" for s in config["autoencoder"]["milestones"]]
        missing = [n for n in needed if not (folder / n).exists()]
        index = {}
        if (folder / "index.jsonl").exists():
            for line in (folder / "index.jsonl").open():
                item = json.loads(line)
                index[item["file"]] = item["sha256"]          # last write wins (ae-best is rewritten)
        mismatched = [n for n, h in index.items() if (folder / n).exists() and file_hash(folder / n) != h]
        entry.update(missing=missing, hash_mismatches=mismatched, packets=len(index))
        if status["stage"] != "complete" or missing or mismatched:
            problems.append(entry)
        rows.append(entry)
    result = {"freeze_id": frozen["freeze_id"], "runs": len(rows), "complete": sum(r["stage"] == "complete" for r in rows),
              "problems": problems, "passed": not problems, "utc": now(), "rows": rows}
    write_json(root / "audit.json", result)
    return result


# ---------------------------------------------------------------------------
# Loading frozen models
# ---------------------------------------------------------------------------

class Frozen:
    def __init__(self, root, config, run, device, score_step=None):
        self.p = Pipeline(root, config, run["dataset"], run["geometry"], run["seed"], device)
        d = self.p.dir
        self.ae = self.p.build_ae()
        self.ae.load_state_dict(torch.load(d / f"ae-{config['autoencoder']['steps']:06d}.pt", map_location="cpu",
                                           weights_only=False)["model"])
        self.ae.eval()
        self.codes = torch.load(d / "codes.pt", map_location="cpu", weights_only=False)
        step = config["score"]["steps"] if score_step is None else score_step
        self.score = self.p.build_score()
        self.score.load_state_dict(torch.load(d / f"score-{step:06d}.pt", map_location="cpu",
                                              weights_only=False)["model"])
        self.score.eval()
        self.diffusion = Diffusion(self.p.group, device=device)

    def generate(self, n, nfe, seed):
        return self.p.generate_images(self.ae, self.codes, self.score, self.diffusion, n, nfe, seed)


def replicate_seed(cell_seed, replicate):
    return torch_seed(np.random.SeedSequence(int(cell_seed), spawn_key=(int(replicate),)))


# ---------------------------------------------------------------------------
# Common-space metrics
# ---------------------------------------------------------------------------

def frechet(a, b):
    a, b = a.cpu().numpy(), b.cpu().numpy()
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2.0 * covmean))


def knn_radii(x, k):
    d = torch.cdist(x, x)
    return d.kthvalue(k + 1, dim=1).values


def precision_recall(real, fake, k=3):
    """k-NN manifold precision/recall (Kynkaanniemi et al. 2019) with matched counts."""
    rr, rf = knn_radii(real, k), knn_radii(fake, k)
    d = torch.cdist(fake, real)
    precision = float((d <= rr[None, :]).any(1).float().mean())
    recall = float((d.T <= rf[None, :]).any(1).float().mean())
    return precision, recall


def nearest_distance(query, bank, chunk=1000):
    out = []
    for i in range(0, query.shape[0], chunk):
        out.append(torch.cdist(query[i:i + chunk], bank).min(1).values)
    return torch.cat(out)


def class_summary(space, images):
    with torch.no_grad():
        probs = torch.softmax(batched(space.model, images), -1)
    pred = probs.argmax(-1)
    counts = torch.bincount(pred, minlength=10).double()
    p = counts / counts.sum()
    entropy = float(-(p[p > 0] * p[p > 0].log()).sum())
    return {"counts": counts.long().tolist(), "entropy_nats": entropy, "classes_covered": int((counts > 0).sum()),
            "mean_confidence": float(probs.max(-1).values.mean()),
            "per_class_confidence": [float(probs.max(-1).values[pred == c].mean()) if bool((pred == c).any()) else None
                                     for c in range(10)]}


def latent_diagnostics(group, codes, generated):
    """Coverage and prior-mismatch diagnostics of the frozen codes and generated latents (raw scale)."""
    mask = codes["euclidean_mask"]
    raw_train = torch.where(mask, codes["train"] * codes["sd"] + codes["mean"], codes["train"])
    out = {"floored_coordinates": codes["floored_coordinates"], "prior": codes["prior"],
           "train_storage_variance": raw_train.var(0).tolist()}
    for f, a, b in zip(group.factors, group.split(raw_train), group.split(generated.cpu())):
        if f.kind == "T":
            z = torch.exp(2j * math.pi * a.to(torch.complex128))
            zg = torch.exp(2j * math.pi * b.to(torch.complex128))
            out["torus_train_circular_resultant"] = z.mean(0).abs().tolist()
            out["torus_generated_circular_resultant"] = zg.mean(0).abs().tolist()
            hist = [torch.histc(a[:, i], bins=20, min=0, max=1).tolist() for i in range(a.shape[1])]
            out["torus_train_phase_histograms"] = hist
        if f.kind == "Q":
            q, qg = group.quaternions(a), group.quaternions(b)
            theta, _ = qangle_axis(q)
            out["su2_train_w_negative_fraction"] = float((q[..., 0] < 0).double().mean())
            out["su2_generated_w_negative_fraction"] = float((qg[..., 0] < 0).double().mean())
            out["su2_train_mean_quaternion"] = q.mean(0).tolist()
            out["su2_train_haar_character_moment_1"] = float((2 * torch.cos(theta) / 2).mean())  # 0 under Haar
    return out


# ---------------------------------------------------------------------------
# Held-out evaluation
# ---------------------------------------------------------------------------

def evaluate_run(root, config, run, device, test, train_features_bank, log=print):
    out_path = Path(root) / "evaluation" / f"{run['id']}.json"
    if out_path.exists():
        return read_json(out_path)
    space = test["space"]
    status = read_json(Path(root) / "runs" / run["id"] / "status.json")
    _, seeds = cell_streams(config, run["seed"], run["dataset"])
    tk = config["test_kid"]
    result = {"id": run["id"], **{k: run[k] for k in ("dataset", "geometry", "seed")},
              "validation_selected_step": status["validation_selected_step"], "endpoints": {}}
    for label, step in (("terminal", config["score"]["steps"]), ("validation_selected", status["validation_selected_step"])):
        frozen = Frozen(root, config, run, device, score_step=step)
        replicates = []
        for r in range(tk["replicates"]):
            t0 = time.perf_counter()
            images, latents, correction = frozen.generate(tk["generated_per_replicate"], tk["nfe"],
                                                          replicate_seed(seeds["test_generation"], r))
            seconds = time.perf_counter() - t0
            fake = space(images)
            value, blocks = kid(test["real"], fake, tk["blocks"], tk["block_size"])
            row = {"replicate": r, "kid": value, "blocks": blocks, "generation_seconds": seconds,
                   "quaternion_correction_max": correction, "outliers": feature_outliers(space, fake)}
            if r == 0:
                precision, recall = precision_recall(test["real"].float(), fake.float())
                nn_gen = nearest_distance(fake.float(), train_features_bank)
                row.update(frechet=frechet(test["real"], fake), precision=precision, recall=recall,
                           classes=class_summary(space, images),
                           nearest_train_distance_mean=float(nn_gen.mean()),
                           nearest_train_distance_median=float(nn_gen.median()))
                if label == "terminal":
                    result["latents"] = latent_diagnostics(frozen.p.group, frozen.codes, latents)
                    save_atomic({"images": (images[:64] * 255).round().to(torch.uint8).cpu()},
                                Path(root) / "evaluation" / f"{run['id']}-grid.pt")
            replicates.append(row)
        result["endpoints"][label] = {"step": step, "replicates": replicates,
                                      "kid_mean": float(np.mean([r["kid"] for r in replicates]))}
    # Reconstruction and prior-only controls with the frozen terminal autoencoder.
    frozen = Frozen(root, config, run, device)
    x = test["images"]
    with torch.no_grad():
        recon = torch.cat([frozen.ae(x[i:i + 1000]) for i in range(0, x.shape[0], 1000)])
    mse = ((recon - x) ** 2).flatten(1).mean(1)
    subset = test["subset_index"]
    recon_kid, _ = kid(test["real"], space(recon[subset]), tk["blocks"], tk["block_size"])
    g = generator(replicate_seed(seeds["test_generation"], 99))
    prior = frozen.diffusion.prior(tk["generated_per_replicate"], g)
    with torch.no_grad():
        prior_images = frozen.ae.decode(frozen.p.unstandardize(frozen.codes, prior))
    prior_features = space(prior_images)
    prior_kid, _ = kid(test["real"], prior_features, tk["blocks"], tk["block_size"])
    result["prior_only_outliers"] = feature_outliers(space, prior_features)
    result["reconstruction"] = {"mse": float(mse.mean()), "l1": float((recon - x).abs().mean()),
                                "psnr_aggregate_db": 10 * math.log10(1 / float(mse.mean())),
                                "psnr_mean_per_image_db": float((10 * torch.log10(1 / mse.clamp_min(1e-12))).mean()),
                                "kid_reconstruction_vs_real": recon_kid}
    result["prior_only_kid"] = prior_kid
    result["utc"] = now()
    write_json(out_path, result)
    log(f"{run['id']} terminal_kid={result['endpoints']['terminal']['kid_mean']:.5f} "
        f"recon_kid={recon_kid:.5f} prior_kid={prior_kid:.4f}")
    return result


def prepare_test(root, dataset, device, audit_result, frozen):
    data = Dataset(dataset)
    data.unlock_test(audit_result["passed"])
    space = load_evaluator(root, dataset, device, frozen["evaluators"][dataset]["sha256"])
    images = torch.from_numpy(data.split("test")[0]).to(device)
    subset = torch.from_numpy(data.indices["test_subset"]).to(device)
    real = space(images[subset])
    train = torch.from_numpy(data.split("train")[0]).to(device)
    return {"space": space, "images": images, "subset_index": subset, "real": real,
            "test_nearest_train": nearest_distance(real.float(), space(train).float())}, space(train).float()


def evaluate_all(root, device, datasets=None, run_ids=None, log=print):
    root = Path(root)
    frozen = read_json(root / "manifest.json")
    result = read_json(root / "audit.json")
    if not result["passed"]:
        raise PermissionError("Audit has not passed; the test set stays locked")
    config = frozen["config"]
    (root / "evaluation").mkdir(exist_ok=True)
    plan = frozen["plan"]
    for dataset in config["datasets"] if datasets is None else datasets:
        runs = [r for r in plan if r["dataset"] == dataset and (run_ids is None or r["id"] in run_ids)]
        if not runs:
            continue
        test, train_bank = prepare_test(root, dataset, device, result, frozen)
        reference = root / "evaluation" / f"{dataset}-real-reference.json"
        if not reference.exists():
            write_json(reference,
                       {"test_nearest_train_distance_mean": float(test["test_nearest_train"].mean()),
                        "test_nearest_train_distance_median": float(test["test_nearest_train"].median()),
                        "real_classes": class_summary(test["space"], test["images"][test["subset_index"]])})
        for run in runs:
            evaluate_run(root, config, run, device, test, train_bank, log)


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------

def classify(lower, upper, threshold):
    if lower > threshold:
        return "practical gain supported"
    if upper < 0:
        return "harm supported"
    if upper < threshold:
        return "practical gain excluded"
    return "inconclusive"


def contrasts(rows, config, endpoint="terminal", bootstrap_seed=24121146, replicates=20000):
    """gain = KID(E12) - KID(candidate) per paired seed; Bonferroni over the frozen family of 8."""
    threshold = config["practical_threshold_kid"]
    family = [(d, g) for d in config["datasets"] for g in config["geometries"] if g != "E12"]
    rng = np.random.default_rng(bootstrap_seed)
    out = []
    for dataset, geometry in family:
        base = {r["seed"]: r["endpoints"][endpoint]["kid_mean"] for r in rows
                if r["dataset"] == dataset and r["geometry"] == "E12"}
        cand = {r["seed"]: r["endpoints"][endpoint]["kid_mean"] for r in rows
                if r["dataset"] == dataset and r["geometry"] == geometry}
        seeds = sorted(set(base) & set(cand))
        gains = np.array([base[s] - cand[s] for s in seeds])
        n = len(gains)
        mean, sd = float(gains.mean()), float(gains.std(ddof=1))
        se = sd / math.sqrt(n)
        tp = stats.t.ppf(0.975, n - 1)
        ts = stats.t.ppf(1 - 0.05 / (2 * len(family)), n - 1)
        boots = gains[rng.integers(0, n, size=(replicates, n))].mean(1)
        lo_s, hi_s = mean - ts * se, mean + ts * se
        out.append({"endpoint": endpoint, "dataset": dataset, "candidate": geometry, "control": "E12", "pairs": n,
                    "complete_pairs": n == config["seeds"], "mean_gain": mean, "sd": sd, "median": float(np.median(gains)),
                    "per_seed": dict(zip(map(int, seeds), map(float, gains))),
                    "pointwise_95": [mean - tp * se, mean + tp * se], "simultaneous_95": [lo_s, hi_s],
                    "bootstrap_pointwise_95": np.quantile(boots, [0.025, 0.975]).tolist(),
                    "bootstrap_simultaneous_95": np.quantile(boots, [0.05 / (2 * len(family)),
                                                                     1 - 0.05 / (2 * len(family))]).tolist(),
                    "outcome": classify(lo_s, hi_s, threshold), "threshold": threshold})
    return out


# ---------------------------------------------------------------------------
# Validation-only controls (no test access)
# ---------------------------------------------------------------------------

def sampling_sensitivity(root, config, run, device, nfes=(64, 128, 256, 512)):
    """First two seeds per cell: validation KID versus NFE at the terminal endpoint, same endpoints."""
    path = Path(root) / "controls" / "sensitivity" / f"{run['id']}.json"
    if path.exists():
        return read_json(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    space = load_evaluator(root, run["dataset"], device)
    data = Dataset(run["dataset"])
    vk = config["validation_kid"]
    xv = torch.from_numpy(data.split("validation")[0]).to(device)
    real = space(xv[torch.from_numpy(validation_kid_indices(run["dataset"], vk["generated"])).to(device)])
    frozen = Frozen(root, config, run, device)
    _, seeds = cell_streams(config, run["seed"], run["dataset"])
    rows = []
    for nfe in nfes:
        t0 = time.perf_counter()
        images, _, _ = frozen.generate(vk["generated"], nfe, seeds["validation_generation"])
        seconds = time.perf_counter() - t0
        value, blocks = kid(real, space(images), vk["blocks"], vk["block_size"])
        rows.append({"nfe": nfe, "validation_kid": value, "blocks": blocks, "generation_seconds": seconds})
    result = {**run, "rows": rows, "utc": now()}
    write_json(path, result)
    return result


def chart_control(root, config, run, device, log=print):
    """Validation-only coordinate-noise control on the same frozen codes and decoder.

    Torus phases are mapped to the fixed representative [-0.5, 0.5); all 12 storage coordinates
    are standardized with training-code statistics; an ordinary Euclidean OU score model (E12
    architecture, 30k updates, same streams) is trained; samples are unstandardized and the
    periodic components wrapped before decoding. Chart-cut dependent by construction.
    """
    path = Path(root) / "controls" / "chart" / f"{run['id']}.json"
    if path.exists():
        return read_json(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen = Frozen(root, config, run, device)
    group = frozen.p.group
    mask = frozen.codes["euclidean_mask"]
    torus = ~mask
    def chart(codes):
        raw = torch.where(mask, codes * frozen.codes["sd"] + frozen.codes["mean"], codes)
        return torch.where(torus, raw - torch.floor(raw + 0.5), raw)
    train, val = chart(frozen.codes["train"]), chart(frozen.codes["validation"])
    mean, sd = train.mean(0), train.std(0, unbiased=False).clamp_min(1e-3)
    ztrain = ((train - mean) / sd).to(device)
    near_cut = float((train[:, torus].abs() > 0.45).double().mean())
    euclid = Diffusion("E12", device=device)
    _, seeds = cell_streams(config, run["seed"], run["dataset"])
    cfg = config["score"]
    model = initialize_layers(ScoreMLP(12, 12, cfg["width"]["E12"], cfg["blocks"]), seeds["score_init"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]), eps=cfg["eps"])
    from .d1 import EpochStream
    stream = EpochStream(ztrain.shape[0], cfg["batch_size"], seeds["score_batches"])
    times, noise = generator(seeds["time"]), generator(seeds["corruption"])
    began = time.perf_counter()
    for step in range(1, cfg["steps"] + 1):
        idx = stream.next().to(device)
        index = torch.randint(0, SCHEDULE.steps + 1, (cfg["batch_size"],), generator=times).to(device)
        normals, uniforms = euclid.draw_noise(cfg["batch_size"], noise, uniform_slots=UNIFORM_SLOTS)
        gu, target, u = euclid.forward(ztrain[idx], index, normals, uniforms)
        loss = ((model(gu.float(), u.float()) - target.float()) ** 2).sum(-1).mean() / 12
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    space = load_evaluator(root, run["dataset"], device)
    data = Dataset(run["dataset"])
    vk = config["validation_kid"]
    xv = torch.from_numpy(data.split("validation")[0]).to(device)
    real = space(xv[torch.from_numpy(validation_kid_indices(run["dataset"], vk["generated"])).to(device)])
    def score(g, u):
        uu = torch.full((g.shape[0],), u, dtype=F64, device=g.device)
        with torch.no_grad():
            return model(g.float(), uu.float()).double() / euclid.sqrt_weights(uu)
    z, _ = euclid.sample(score, vk["generated"], vk["nfe"], generator(seeds["validation_generation"]))
    raw = z * sd.to(device) + mean.to(device)
    outside = float((raw[:, torus.to(device)].abs() >= 0.5).double().mean())
    stored = torch.where(torus.to(device), torch.remainder(raw, 1.0), raw)
    with torch.no_grad():
        images = frozen.ae.decode(stored)
    value, blocks = kid(real, space(images), vk["blocks"], vk["block_size"])
    status = read_json(Path(root) / "runs" / run["id"] / "status.json")
    intrinsic = [e for e in status["validation_kid"] if e["step"] == cfg["steps"]][0]["kid"]
    result = {**run, "cut": "[-0.5, 0.5) representative of each torus coordinate", "training_seconds": time.perf_counter() - began,
              "train_codes_within_0.05_of_cut_fraction": near_cut,
              "generated_torus_coordinates_outside_chart_fraction": outside,
              "chart_validation_kid": value, "chart_blocks": blocks, "intrinsic_validation_kid_terminal": intrinsic,
              "note": "validation-only, chart-cut dependent; not a topology-free equivalent model", "utc": now()}
    write_json(path, result)
    log(f"chart control {run['id']}: chart KID {value:.5f} vs intrinsic {intrinsic:.5f}")
    return result


# ---------------------------------------------------------------------------
# Compact tables
# ---------------------------------------------------------------------------

def write_tables(root, output):
    import csv
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frozen = read_json(root / "manifest.json")
    config = frozen["config"]
    rows = [read_json(p) for p in sorted((root / "evaluation").glob("*-s[0-9].json"))]
    per_run = []
    for r in rows:
        status = read_json(root / "runs" / r["id"] / "status.json")
        t = r["endpoints"]["terminal"]
        v = r["endpoints"]["validation_selected"]
        first = t["replicates"][0]
        per_run.append({"dataset": r["dataset"], "geometry": r["geometry"], "seed": r["seed"],
                        "terminal_kid": t["kid_mean"], "terminal_kid_rep0": t["replicates"][0]["kid"],
                        "terminal_kid_rep1": t["replicates"][1]["kid"], "selected_step": v["step"],
                        "selected_kid": v["kid_mean"], "frechet": first["frechet"], "precision": first["precision"],
                        "recall": first["recall"], "class_entropy": first["classes"]["entropy_nats"],
                        "classes_covered": first["classes"]["classes_covered"],
                        "nearest_train_distance_mean": first["nearest_train_distance_mean"],
                        "recon_psnr_db": r["reconstruction"]["psnr_aggregate_db"], "recon_mse": r["reconstruction"]["mse"],
                        "recon_kid": r["reconstruction"]["kid_reconstruction_vs_real"], "prior_only_kid": r["prior_only_kid"],
                        "generated_images_with_feature_over_10": first["outliers"]["images_any_abs_over_threshold"],
                        "validation_kid_terminal": [e["kid"] for e in status["validation_kid"]][-1],
                        "ae_val_psnr_terminal": status["autoencoder_terminal"]["psnr_aggregate_db"],
                        "score_val_dsm_terminal": status["score_terminal"]["validation_dsm"],
                        "ae_seconds": status["timings"].get("autoencoder_seconds"),
                        "score_seconds": status["timings"].get("score_seconds"),
                        "generation_seconds_5000": first["generation_seconds"],
                        "encoder_parameters": status["parameters"]["encoder"],
                        "decoder_parameters": status["parameters"]["decoder"],
                        "score_parameters": status["parameters"]["score"]})
    def dump(name, table):
        if table:
            with (output / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)
    dump("per_run.csv", per_run)
    family = []
    for endpoint in ("terminal", "validation_selected"):
        for c in contrasts(rows, config, endpoint):
            family.append({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in c.items()})
    dump("contrasts.csv", family)
    controls = [read_json(p) for p in sorted((root / "controls" / "chart").glob("*.json"))]
    dump("chart_control.csv", [{k: v for k, v in c.items() if k != "chart_blocks"} for c in controls])
    sens = []
    for p in sorted((root / "controls" / "sensitivity").glob("*.json")):
        s = read_json(p)
        sens.extend({"id": s["id"], "dataset": s["dataset"], "geometry": s["geometry"], "seed": s["seed"],
                     "nfe": row["nfe"], "validation_kid": row["validation_kid"],
                     "generation_seconds_1024": row["generation_seconds"]} for row in s["rows"])
    dump("sensitivity.csv", sens)
    return {"per_run": per_run, "contrasts": family}
