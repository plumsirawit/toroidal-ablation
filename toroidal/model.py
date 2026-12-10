"""Residual networks on the universal cover of a flat product space."""

import math

import torch
from torch import nn


PERIOD = math.tau


def periodic_features(z: torch.Tensor, k: int) -> torch.Tensor:
    if k == 0:
        return z
    phase = PERIOD * z[..., -k:]
    circle = torch.stack((phase.cos(), phase.sin()), dim=-1).flatten(-2) / PERIOD
    return torch.cat((z[..., :-k], circle), dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, d: int, k: int, width: int):
        super().__init__()
        self.k = k
        self.input = nn.Linear(d + k, width)
        self.output = nn.Linear(width, d)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.output(torch.relu(self.input(periodic_features(z, self.k))))


class AdditionNet(nn.Module):
    def __init__(self, d: int, k: int, width: int, depth: int, classes: int, seed: int):
        super().__init__()
        if not (d >= 1 and 0 <= k <= d and width >= 1 and depth >= 1):
            raise ValueError("Require d, width and depth >= 1 and 0 <= k <= d")
        self.k = k
        self.encoder_a = nn.Embedding(97, d)
        self.encoder_b = nn.Embedding(97, d)
        self.blocks = nn.ModuleList(ResidualBlock(d, k, width) for _ in range(depth))
        self.decoder = nn.Linear(d + k, classes)

        # The two embeddings sum to an initial coordinate standard deviation of 1/(2π).
        # A circle pair has the same squared norm as one Euclidean coordinate in expectation.
        generator = torch.Generator().manual_seed(seed)
        nn.init.normal_(self.encoder_a.weight, std=1 / (PERIOD * math.sqrt(2)), generator=generator)
        nn.init.normal_(self.encoder_b.weight, std=1 / (PERIOD * math.sqrt(2)), generator=generator)
        for block in self.blocks:
            nn.init.normal_(block.input.weight, std=math.sqrt(2 / d), generator=generator)
            nn.init.normal_(block.output.weight, std=0.25 / math.sqrt(depth * width), generator=generator)
            nn.init.zeros_(block.input.bias)
            nn.init.zeros_(block.output.bias)
        nn.init.normal_(self.decoder.weight, std=1 / math.sqrt(d), generator=generator)
        nn.init.zeros_(self.decoder.bias)

    def from_latent(self, z: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            z = block(z)
        return self.decoder(periodic_features(z, self.k))

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        z = self.encoder_a(pairs[..., 0]) + self.encoder_b(pairs[..., 1])
        return self.from_latent(z)


def parameters(d: int, k: int, width: int, depth: int, classes: int) -> int:
    return 194 * d + depth * (width * (2 * d + k + 1) + d) + classes * (d + k + 1)


def matching_width(d: int, k: int, base_width: int, depth: int, classes: int) -> int:
    target = parameters(d, 0, base_width, depth, classes)
    intercept = parameters(d, k, 0, depth, classes)
    ideal = (target - intercept) / (depth * (2 * d + k + 1))
    return max(1, math.floor(ideal + 0.5))


def step_flops(d: int, k: int, width: int, depth: int, classes: int, batch: int) -> int:
    """Analytical training cost proxy. See README for the counting convention."""
    linear = depth * (6 * width * (2 * d + k) + width + d) + 6 * classes * (d + k) + classes
    activation_and_residual = depth * (2 * width + 2 * d)
    periodic = (depth + 1) * 12 * k
    loss_and_embeddings = 8 * classes + 3 * d
    adamw = 15 * parameters(d, k, width, depth, classes)
    return batch * (linear + activation_and_residual + periodic + loss_and_embeddings) + adamw
