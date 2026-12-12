"""Encoder transformer on a mixed Euclidean and circumference-one residual stream."""
from math import pi, sqrt

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, d, features, width):
        super().__init__()
        self.qkv = nn.Linear(features, 96)
        self.output = nn.Linear(32, d)
        self.expand = nn.Linear(features, width)
        self.contract = nn.Linear(width, d)

    def forward(self, z, features, valid):
        batch, length, _ = z.shape
        r = features(z)
        query_bias, key_bias, value_bias = self.qkv.bias.chunk(3)
        # The key bias adds the same scalar to every unmasked score for a
        # query and head. Cancel it algebraically to avoid spurious FP32
        # Adam updates to a direction with identically zero gradient.
        bias = torch.cat((query_bias, 0 * key_bias, value_bias))
        q, k, v = F.linear(F.layer_norm(r, (r.shape[-1],)), self.qkv.weight, bias).reshape(
            batch, length, 3, 4, 8
        ).permute(2, 0, 3, 1, 4).unbind()
        scores = (q @ k.transpose(-1, -2)) / sqrt(8)
        if valid is not None:
            scores = scores.masked_fill(~valid[:, None, None, :], -torch.inf)
        attended = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, length, 32)
        z = z + self.output(attended)
        s = features(z)
        return z + self.contract(F.gelu(self.expand(F.layer_norm(s, (s.shape[-1],)))))


class Transformer(nn.Module):
    def __init__(self, rank, classes, d, k, width, seed, depth=2):
        super().__init__()
        self.d, self.k = d, k
        self.query = 5 ** rank
        self.token = nn.Parameter(torch.empty(self.query + 1, d))
        self.position = nn.Parameter(torch.empty(9, d))
        self.blocks = nn.ModuleList(Block(d, d + k, width) for _ in range(depth))
        self.heads = nn.ModuleList(nn.Linear(d + k, classes) for _ in range(rank))
        embedding_rng = torch.Generator().manual_seed(seed + 100_000)
        weight_rng = torch.Generator().manual_seed(seed + 200_000)
        with torch.no_grad():
            for table in (self.token, self.position):
                table.normal_(std=1 / (2 * pi * sqrt(2)), generator=embedding_rng)
            for block in self.blocks:
                for projection in block.qkv.weight.chunk(3):
                    nn.init.xavier_uniform_(projection, generator=weight_rng)
                nn.init.zeros_(block.qkv.bias)
                for layer in (block.output, block.expand, block.contract):
                    self.initialize(layer, weight_rng)
                block.output.weight.mul_(0.25 / sqrt(depth))
                block.contract.weight.mul_(0.25 / sqrt(depth))
            for head in self.heads:
                self.initialize(head, weight_rng)

    @staticmethod
    def initialize(layer, rng):
        nn.init.xavier_uniform_(layer.weight, generator=rng)
        nn.init.zeros_(layer.bias)

    def features(self, z):
        if self.k == 0:
            return z
        real, phase = z.split((self.d - self.k, self.k), dim=-1)
        angle = (phase - phase.detach().round()) * (2 * pi)
        periodic = torch.stack((angle.cos(), angle.sin()), dim=-1).flatten(-2) / (2 * pi)
        return torch.cat((real, periodic), dim=-1)

    def embed(self, operands):
        ids = F.pad(operands, (0, 1), value=self.query)
        return self.token[ids] + self.position[:ids.shape[1]]

    def encode(self, z, valid=None):
        for block in self.blocks:
            z = block(z, self.features, valid)
        return z

    def forward(self, operands, valid=None):
        if valid is not None:
            valid = F.pad(valid, (0, 1), value=True)
        query = self.features(self.encode(self.embed(operands), valid)[:, -1])
        return torch.stack([head(query) for head in self.heads], dim=1)


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def matched_width(rank, classes, d, k, depth=2, baseline_width=128):
    with torch.random.fork_rng(devices=[]):
        target = parameter_count(Transformer(rank, classes, d, 0, baseline_width, 0, depth))
        minimum = parameter_count(Transformer(rank, classes, d, k, 1, 0, depth))
        slope = parameter_count(Transformer(rank, classes, d, k, 2, 0, depth)) - minimum
    return min(range(1, baseline_width + 1),
               key=lambda width: abs(minimum + (width - 1) * slope - target))
