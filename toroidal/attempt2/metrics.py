"""Full-split losses and margins, plus a fixed small latent probe."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from toroidal.model import periodic_features


@torch.inference_mode()
def evaluate(model, data, chunk=2048):
    pairs, targets = data
    stats = []
    all_margins = []
    for x, y in zip(pairs.split(chunk), targets.split(chunk), strict=True):
        logits = model(x)
        values, indices = logits.topk(2, dim=-1)
        is_correct = logits.argmax(dim=-1) == y
        alternative = torch.where(indices[:, 0] == y, values[:, 1], values[:, 0])
        margins = logits.gather(1, y[:, None]).squeeze(1) - alternative
        all_margins.append(margins)
        stats.append(torch.stack((F.cross_entropy(logits, y, reduction="sum"),
                                  is_correct.sum(), logits.square().sum(), logits.abs().max())))
    sums = torch.stack(stats).cpu().numpy()
    margins = torch.cat(all_margins).cpu().numpy()
    n = targets.numel()
    return {
        "loss": float(sums[:, 0].sum(dtype=np.float64) / n),
        "accuracy": float(sums[:, 1].sum(dtype=np.float64) / n),
        "margin_mean": float(np.mean(margins, dtype=np.float64)),
        "margin_quantiles": np.quantile(margins, (0.05, 0.25, 0.5, 0.75, 0.95)).tolist(),
        "margin_positive_fraction": float(np.mean(margins > 0)),
        "logit_rms": float(np.sqrt(sums[:, 2].sum(dtype=np.float64) / (n * model.decoder.out_features))),
        "logit_abs_max": float(sums[:, 3].max()),
        "examples": n,
    }


@torch.inference_mode()
def latent_probe(model, split_pairs, bins):
    train, validation = split_pairs
    pairs = torch.cat((train, validation))
    z = model.encoder_a(pairs[:, 0]) + model.encoder_b(pairs[:, 1])
    states = [z]
    for block in model.blocks:
        z = block(z)
        states.append(z)
    k = model.k
    feature_norms = None
    if k:
        encoded = periodic_features(torch.stack(states), k)[..., -2 * k:]
        feature_norms = encoded.unflatten(-1, (k, 2)).norm(dim=-1).cpu().numpy()
    coordinates = torch.stack(states).cpu().numpy()
    result = {}
    for name, section in (("train", slice(0, len(train))), ("validation", slice(len(train), None))):
        layers = []
        for index, layer in enumerate(coordinates[:, section]):
            n_real = layer.shape[1] - k
            real, lifted = layer[:, :n_real], layer[:, n_real:]
            item = {"real_coordinate_rms": float(np.sqrt(np.mean(real**2))) if n_real else None,
                    "real_vector_norm_mean": float(np.linalg.norm(real, axis=1).mean()) if n_real else None}
            if k:
                norms = feature_norms[index, section]
                phase = np.mod(lifted.astype(np.float64), 1.0)
                item.update(periodic_lift_rms=float(np.sqrt(np.mean(lifted**2))),
                            periodic_feature_rms=float(np.sqrt(np.mean(norms**2))),
                            periodic_feature_max=float(norms.max()),
                            wrapped_phase_histogram=np.histogram(phase, bins=bins, range=(0, 1))[0].tolist())
            layers.append(item)
        result[name] = layers
    return result


def validation_improves(record, best):
    return best is None or record["validation"]["loss"] < best["validation"]["loss"]


def check_finite(record):
    for name in ("train", "validation"):
        if not math.isfinite(record[name]["loss"]):
            raise FloatingPointError(f"Nonfinite {name} loss at step {record['step']}")
