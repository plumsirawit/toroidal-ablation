"""Ordered fusion, multiplicative residual blocks and matched categorical heads."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from toroidal.model import ResidualBlock
from .group import GROUPS


class GroupNet(nn.Module):
    def __init__(self, group, width, depth, classes, seed):
        super().__init__()
        self.group = GROUPS[group]
        d = self.group.dimensions
        self.left = nn.Embedding(125, d)
        self.right = nn.Embedding(125, d)
        self.blocks = nn.ModuleList(ResidualBlock(d, 0, width) for _ in range(depth))
        self.heads = nn.ModuleList(nn.Linear(d, size) for size in classes)
        rng = torch.Generator().manual_seed(seed)
        for table, offset in ((self.left, 2_000_000), (self.right, 3_000_000)):
            table_rng = torch.Generator().manual_seed(seed + offset)
            nn.init.normal_(table.weight, std=1/(math.tau*math.sqrt(2)), generator=table_rng)
        for block in self.blocks:
            nn.init.normal_(block.input.weight, std=math.sqrt(2/d), generator=rng)
            nn.init.normal_(block.output.weight, std=.25/math.sqrt(depth*width), generator=rng)
            nn.init.zeros_(block.input.bias)
            nn.init.zeros_(block.output.bias)
        for head in self.heads:
            nn.init.normal_(head.weight, std=1/math.sqrt(d), generator=rng)
            nn.init.zeros_(head.bias)

    @property
    def tables(self):
        return (self.left.weight, self.right.weight)

    def from_latent(self, state, use_bracket=True):
        for block in self.blocks:
            residual = block.output(F.relu(block.input(state)))
            state = self.group.product(state, residual, use_bracket)
        return tuple(head(state) for head in self.heads)

    def forward(self, pairs, use_bracket=True):
        state = self.group.product(self.left(pairs[:, 0]), self.right(pairs[:, 1]), use_bracket)
        return self.from_latent(state, use_bracket)


def loss_for(logits, labels):
    return torch.stack([F.cross_entropy(logits[j], labels[:, j]) for j in range(3)]).mean()
