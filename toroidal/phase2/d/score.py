"""Euclidean residual MLP score network shared by every geometry.

Input: invariant latent features concatenated with a 64-dimensional Fourier time
embedding (sin, cos of 2 pi f u for 32 frequencies log-spaced from 1 to 100).
Output: sqrt(w) * score in the intrinsic Lie algebra coordinates (scaled-output form).
"""

import math

import numpy as np
import torch
from torch import nn


TIME_FREQUENCIES = 32


class TimeEmbedding(nn.Module):
    def __init__(self, count=TIME_FREQUENCIES, low=1.0, high=100.0):
        super().__init__()
        frequencies = torch.from_numpy(np.logspace(math.log10(low), math.log10(high), count)).float()
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.width = 2 * count

    def forward(self, u):
        phase = 2.0 * math.pi * u.unsqueeze(-1) * self.frequencies
        return torch.cat([torch.sin(phase), torch.cos(phase)], -1)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inner = nn.Linear(width, width)
        self.outer = nn.Linear(width, width)

    def forward(self, h):
        return h + self.outer(nn.functional.silu(self.inner(h)))


class ScoreMLP(nn.Module):
    def __init__(self, feature_dim, intrinsic_dim, width, blocks=4):
        super().__init__()
        self.time = TimeEmbedding()
        self.input = nn.Linear(feature_dim + self.time.width, width)
        self.blocks = nn.ModuleList(Residual(width) for _ in range(blocks))
        self.output = nn.Linear(width, intrinsic_dim)

    def forward(self, features, u):
        h = self.input(torch.cat([features, self.time(u)], -1))
        for block in self.blocks:
            h = block(h)
        return self.output(h)


def initialize(module, generator, residual_scale=0.1):
    """Deterministic fan-in initialization from a dedicated CPU generator.

    Weights ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)) (PyTorch's default bound), biases zero.
    Residual output weights are scaled by `residual_scale`; the output bias is zero.
    Every geometry uses this same policy.
    """
    for name, layer in module.named_modules():
        if isinstance(layer, nn.Linear):
            bound = 1.0 / math.sqrt(layer.in_features)
            with torch.no_grad():
                weight = torch.empty(layer.weight.shape, dtype=torch.float32)
                weight.uniform_(-bound, bound, generator=generator)
                if name.endswith(".outer"):
                    weight.mul_(residual_scale)
                layer.weight.copy_(weight)
                layer.bias.zero_()
    return module


def build_score(group, width, blocks, generator):
    model = ScoreMLP(group.feature_dim, group.intrinsic_dim, width, blocks)
    return initialize(model, generator)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def initialize_layers(module, stream_seed, residual_scale=0.1):
    """D1 variant of `initialize` with one generator per layer name.

    Layers with identical shapes get identical draws across geometries within a seed.
    Only the input layer (feature width) and the T12 width differ.
    """
    from .autoencoder import layer_generator
    for name, layer in module.named_modules():
        if isinstance(layer, nn.Linear):
            bound = 1.0 / math.sqrt(layer.in_features)
            with torch.no_grad():
                weight = torch.empty(layer.weight.shape, dtype=torch.float32)
                weight.uniform_(-bound, bound, generator=layer_generator(stream_seed, name))
                if name.endswith(".outer"):
                    weight.mul_(residual_scale)
                layer.weight.copy_(weight)
                layer.bias.zero_()
    return module
