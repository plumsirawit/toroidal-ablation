"""Scalar lifted degree blocks using the unchanged Attempt 1 backbone."""

import torch
from torch import nn
import torch.nn.functional as F

from toroidal.model import AdditionNet, periodic_features


def residual_branch(block, z):
    return block.output(torch.relu(block.input(periodic_features(z, block.k))))


def degree_block(block, z, degree):
    return z * degree + residual_branch(block, z)


class DegreeNet(AdditionNet):
    def __init__(self, k, width, classes, seed, degrees=None):
        super().__init__(1, k, width, 3, classes, seed)
        if degrees is not None and (not k or len(degrees) != 3 or
                                    any(type(m) is not int or abs(m) > 4 for m in degrees)):
            raise ValueError("Expected three supported integer degrees for a circle")
        self.fixed = tuple(degrees) if degrees is not None else None

    def embed(self, pairs):
        return self.encoder_a(pairs[..., 0]) + self.encoder_b(pairs[..., 1])

    def resolved_degrees(self, degrees):
        degrees = self.fixed if degrees is None else degrees
        if not self.k:
            if degrees is not None:
                raise ValueError("The Euclidean control has no degrees")
            return (1, 1, 1)
        if isinstance(degrees, torch.Tensor):
            if degrees.shape != (3,) or degrees.dtype not in (torch.int32, torch.int64):
                raise TypeError("A sampled degree triple must be an integer tensor")
        elif degrees is None or len(degrees) != 3 or any(type(x) is not int for x in degrees):
            raise TypeError("Expected a triple of integers")
        return degrees

    def states(self, z, degrees=None):
        active = self.resolved_degrees(degrees)
        states = [z]
        for block, degree in zip(self.blocks, active, strict=True):
            z = block(z) if type(degree) is int and degree == 1 else degree_block(block, z, degree)
            states.append(z)
        return states

    def from_latent(self, z, degrees=None):
        return self.decoder(periodic_features(self.states(z, degrees)[-1], self.k))

    def forward(self, pairs, degrees=None):
        return self.from_latent(self.embed(pairs), degrees)


class DeployedModel(nn.Module):
    """A fixed deployment triple for the shared metrics code."""

    def __init__(self, model, degrees):
        super().__init__()
        self.model, self.degrees = model, degrees

    @property
    def decoder(self):
        return self.model.decoder

    def forward(self, pairs):
        return self.model(pairs, self.degrees)


@torch.no_grad()
def conditional_losses(model, states, degrees, layer, targets):
    """Enumerate a single integer coordinate, sharing its unchanged prefix."""
    start = states[layer].detach()
    correction = residual_branch(model.blocks[layer], start)
    losses = []
    for degree in range(-4, 5):
        z = start * degree + correction
        for index in range(layer + 1, 3):
            z = degree_block(model.blocks[index], z, degrees[index])
        losses.append(F.cross_entropy(model.decoder(periodic_features(z, 1)), targets))
    return torch.stack(losses)
