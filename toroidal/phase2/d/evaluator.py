"""Frozen per-dataset evaluation classifier and the KID-style polynomial MMD^2.

The classifier (Conv 32/64 with pooling, 128-dimensional penultimate features, linear
10-class head) is trained from scratch on training images and labels only, with Adam
lr 0.001, batch 128 and 10,000 updates. The checkpoint with the earliest best validation
accuracy is selected. Labels are used for evaluation only, never for generative training.
"""

import math

import numpy as np
import torch
from torch import nn

from .autoencoder import fan_in_initialize


EVALUATOR_ENTROPY = 24121141
GATES = {"mnist": 0.97, "fashion-mnist": 0.85}


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.dense = nn.Linear(64 * 7 * 7, 128)
        self.head = nn.Linear(128, 10)

    def features(self, x):
        h = nn.functional.max_pool2d(nn.functional.relu(self.conv1(x)), 2)
        h = nn.functional.max_pool2d(nn.functional.relu(self.conv2(h)), 2)
        return nn.functional.relu(self.dense(h.flatten(1)))

    def forward(self, x):
        return self.head(self.features(x))


def evaluator_seed(dataset_index):
    sequence = np.random.SeedSequence(EVALUATOR_ENTROPY, spawn_key=(100 + dataset_index,))
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


@torch.no_grad()
def batched(fn, x, size=2048):
    return torch.cat([fn(x[i:i + size]) for i in range(0, x.shape[0], size)])


def accuracy(model, x, y):
    model.eval()
    logits = batched(model, x)
    return float((logits.argmax(-1) == y).float().mean())


def train_classifier(x, y, xv, yv, seed, steps=10000, every=500, log=print):
    device = x.device
    model = fan_in_initialize(Classifier(), seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = torch.Generator()
    batches.manual_seed(seed + 1)
    best, best_state, best_step, history = -1.0, None, 0, []
    order, cursor = torch.randperm(x.shape[0], generator=batches), 0
    for step in range(1, steps + 1):
        if cursor + 128 > x.shape[0]:
            order, cursor = torch.randperm(x.shape[0], generator=batches), 0
        idx = order[cursor:cursor + 128].to(device)
        cursor += 128
        model.train()
        loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % every == 0:
            acc = accuracy(model, xv, yv)
            history.append({"step": step, "validation_accuracy": acc, "minibatch_loss": float(loss)})
            if acc > best:
                best, best_step = acc, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            log(f"evaluator step={step} val_acc={acc:.4f}")
    model.load_state_dict(best_state)
    model.eval()
    return model, {"selected_step": best_step, "validation_accuracy": best, "history": history}


def calibration(model, x, y, bins=15):
    """Expected calibration error and mean negative log-likelihood on a labelled split."""
    with torch.no_grad():
        logits = batched(model, x)
        probs = torch.softmax(logits, -1)
        conf, pred = probs.max(-1)
        correct = (pred == y).float()
        ece = 0.0
        edges = torch.linspace(0, 1, bins + 1, device=x.device)
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (conf > lo) & (conf <= hi)
            if mask.any():
                ece += float(mask.float().mean() * (conf[mask].mean() - correct[mask].mean()).abs())
        nll = float(nn.functional.cross_entropy(logits, y))
    return {"ece": ece, "nll": nll, "accuracy": float(correct.mean())}


class FeatureSpace:
    """Frozen classifier features standardized by training-feature mean and SD (floor 1e-3)."""

    def __init__(self, model, train_images):
        self.model = model.eval()
        with torch.no_grad():
            f = batched(model.features, train_images).double()
        self.mean = f.mean(0)
        self.sd = f.std(0, unbiased=False).clamp_min(1e-3)
        self.floored = int((f.std(0, unbiased=False) < 1e-3).sum())

    def __call__(self, images):
        with torch.no_grad():
            f = batched(self.model.features, images).double()
        return (f - self.mean) / self.sd


def polynomial_kernel(a, b):
    return (1.0 + a @ b.T / a.shape[1]) ** 3


def kid_block(real, fake):
    """Unbiased polynomial MMD^2 with diagonal exclusion; negative values are kept."""
    n, m = real.shape[0], fake.shape[0]
    krr = polynomial_kernel(real, real)
    kff = polynomial_kernel(fake, fake)
    krf = polynomial_kernel(real, fake)
    return float((krr.sum() - krr.diagonal().sum()) / (n * (n - 1))
                 + (kff.sum() - kff.diagonal().sum()) / (m * (m - 1)) - 2.0 * krf.mean())


def kid(real_features, fake_features, blocks, size):
    """Average of `blocks` disjoint block estimates of `size` real and `size` generated points."""
    if real_features.shape[0] < blocks * size or fake_features.shape[0] < blocks * size:
        raise ValueError("Not enough points for disjoint KID blocks")
    values = [kid_block(real_features[i * size:(i + 1) * size], fake_features[i * size:(i + 1) * size])
              for i in range(blocks)]
    return float(np.mean(values)), values
