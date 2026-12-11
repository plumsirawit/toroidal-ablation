"""Deterministic group-valued image autoencoder (D1 reference architecture).

Encoder: Conv 1->32 and 32->64 (kernel 4, stride 2, padding 1, SiLU), flatten 64x7x7,
Linear -> 128 (SiLU), Linear -> d = 12 real algebra coordinates. The final layer is scaled
by 0.1 for every geometry. The algebra vector is mapped to G factorwise: identity on R,
quotient on T, quaternion exponential on SU(2).

Decoder: invariant features of the group-valued code -> Linear 128 (SiLU) -> Linear
64x7x7 (SiLU) -> transposed conv 64->32 (SiLU) -> 32->1 (sigmoid). There is no skip
around the bottleneck; the decoder sees only invariant features of the code.
"""

import hashlib
import math

import torch
from torch import nn

from .groups import F64, ProductGroup, qexp


def layer_generator(stream_seed, layer_name):
    """Per-layer CPU generator, so identically shaped layers get identical draws across geometries."""
    digest = hashlib.sha256(f"{stream_seed}:{layer_name}".encode()).digest()
    g = torch.Generator()
    g.manual_seed(int.from_bytes(digest[:8], "little"))
    return g


def fan_in_initialize(module, stream_seed, scales=None):
    """U(-1/sqrt(fan_in), 1/sqrt(fan_in)) weights and zero biases for conv and linear layers.

    Transposed convolutions use their PyTorch fan-in (weight.size(1) * kernel area).
    `scales` maps layer names to multipliers.
    """
    scales = scales or {}
    for name, layer in module.named_modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
            weight = layer.weight
            if isinstance(layer, nn.ConvTranspose2d):
                fan_in = weight.shape[1] * weight.shape[2] * weight.shape[3]
            else:
                fan_in = weight[0].numel()
            bound = 1.0 / math.sqrt(fan_in)
            values = torch.empty(weight.shape, dtype=torch.float32)
            values.uniform_(-bound, bound, generator=layer_generator(stream_seed, name))
            with torch.no_grad():
                weight.copy_(values * scales.get(name, 1.0))
                layer.bias.zero_()
    return module


class Encoder(nn.Module):
    def __init__(self, intrinsic_dim, channels=(32, 64), hidden=128):
        super().__init__()
        c1, c2 = channels
        self.conv1 = nn.Conv2d(1, c1, 4, 2, 1)
        self.conv2 = nn.Conv2d(c1, c2, 4, 2, 1)
        self.dense = nn.Linear(c2 * 7 * 7, hidden)
        self.head = nn.Linear(hidden, intrinsic_dim)

    def forward(self, x):
        h = nn.functional.silu(self.conv1(x))
        h = nn.functional.silu(self.conv2(h))
        h = nn.functional.silu(self.dense(h.flatten(1)))
        return self.head(h)


class Decoder(nn.Module):
    def __init__(self, feature_dim, channels=(32, 64), hidden=128):
        super().__init__()
        c1, c2 = channels
        self.c2 = c2
        self.dense = nn.Linear(feature_dim, hidden)
        self.expand = nn.Linear(hidden, c2 * 7 * 7)
        self.up1 = nn.ConvTranspose2d(c2, c1, 4, 2, 1)
        self.up2 = nn.ConvTranspose2d(c1, 1, 4, 2, 1)

    def forward(self, features):
        h = nn.functional.silu(self.dense(features))
        h = nn.functional.silu(self.expand(h)).view(-1, self.c2, 7, 7)
        h = nn.functional.silu(self.up1(h))
        return torch.sigmoid(self.up2(h))


def algebra_to_group(group, v):
    """Differentiable map from encoder algebra coordinates to stored group elements (FP32)."""
    parts = []
    for f, a in zip(group.factors, group.split_algebra(v)):
        if f.kind == "R":
            parts.append(a)
        elif f.kind == "T":
            parts.append(a - torch.floor(a))   # quotient; derivative 1 away from the measure-zero cut
        else:
            parts.append(qexp(a.reshape(*a.shape[:-1], -1, 3)).reshape(*a.shape[:-1], -1))
    return torch.cat(parts, -1)


class GroupAutoencoder(nn.Module):
    def __init__(self, group_name, channels=(32, 64), hidden=128, decoder_hidden=None):
        super().__init__()
        self.group = ProductGroup(group_name)
        self.encoder = Encoder(self.group.intrinsic_dim, channels, hidden)
        self.decoder = Decoder(self.group.feature_dim, channels, hidden if decoder_hidden is None else decoder_hidden)

    def encode(self, x):
        return algebra_to_group(self.group, self.encoder(x))

    def decode(self, g):
        return self.decoder(self.group.features(g).to(torch.float32))

    def forward(self, x):
        return self.decode(self.encode(x))


def build_autoencoder(group_name, stream_seed, **kwargs):
    model = GroupAutoencoder(group_name, **kwargs)
    return fan_in_initialize(model, stream_seed, scales={"encoder.head": 0.1})


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
