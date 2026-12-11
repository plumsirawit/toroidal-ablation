"""Factorized product groups R^r x T^k x SU(2)^n with the right-multiplication convention.

Group elements are stored as FP64 tensors of shape (..., storage_dim) in the order
Euclidean coordinates, torus phases (turns, canonical representative in [0, 1)), and
unit quaternions (w, x, y, z). Lie algebra vectors have shape (..., intrinsic_dim) in the
same factor order, using the orthonormal bases of the chosen metrics:

* R^r: the standard basis.
* T: the coordinate in turns (circumference-one metric).
* SU(2): the imaginary quaternion basis (i, j, k), which is orthonormal for the round
  unit-radius S^3 metric. Its bracket is twice the cross product.

A tangent increment v at g is applied as g <- g exp(v) (left trivialization).
"""

import math
from dataclasses import dataclass

import torch


F64 = torch.float64
NORM_TOLERANCE = 1e-9  # largest admissible quaternion norm drift before renormalization


# ---------------------------------------------------------------------------
# Quaternions
# ---------------------------------------------------------------------------

def qmul(q, r):
    """Hamilton product (w1 w2 - v1.v2, w1 v2 + w2 v1 + v1 x v2)."""
    w1, v1 = q[..., :1], q[..., 1:]
    w2, v2 = r[..., :1], r[..., 1:]
    w = w1 * w2 - (v1 * v2).sum(-1, keepdim=True)
    v = w1 * v2 + w2 * v1 + torch.linalg.cross(v1, v2, dim=-1)
    return torch.cat([w, v], -1)


def qinv(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def qexp(eta):
    """exp(eta) = (cos|eta|, sinc(|eta|) eta) with a stable zero limit."""
    norm = torch.linalg.vector_norm(eta, dim=-1, keepdim=True)
    small = norm < 1e-4
    safe = torch.where(small, torch.ones_like(norm), norm)
    n2 = norm * norm
    sinc = torch.where(small, 1.0 - n2 / 6.0 + n2 * n2 / 120.0, torch.sin(safe) / safe)
    return torch.cat([torch.cos(norm), sinc * eta], -1)


def qangle_axis(r):
    """theta in [0, pi] and unit axis n with r = (cos theta, n sin theta).

    The axis is arbitrary (e_x) when the imaginary part vanishes (theta = 0 or pi).
    """
    w, v = r[..., 0], r[..., 1:]
    vn = torch.linalg.vector_norm(v, dim=-1)
    theta = torch.atan2(vn, w)
    tiny = vn < 1e-300
    safe = torch.where(tiny, torch.ones_like(vn), vn)
    axis = v / safe.unsqueeze(-1)
    fallback = torch.zeros_like(v)
    fallback[..., 0] = 1.0
    axis = torch.where(tiny.unsqueeze(-1), fallback, axis)
    return theta, axis


def qnormalize(q):
    """Return the normalized quaternion and the largest absolute norm correction."""
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    correction = (norm - 1.0).abs().max() if q.numel() else torch.zeros((), dtype=q.dtype)
    return q / norm, float(correction)


# ---------------------------------------------------------------------------
# Product groups
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Factor:
    kind: str   # "R", "T" or "Q"
    count: int  # number of coordinates (R, T) or SU(2) copies (Q)

    @property
    def intrinsic(self):
        return self.count * (3 if self.kind == "Q" else 1)

    @property
    def storage(self):
        return self.count * (4 if self.kind == "Q" else 1)

    @property
    def features(self):
        return self.count * {"R": 1, "T": 2, "Q": 4}[self.kind]


GROUPS = {
    # D0 synthetic geometries
    "R3": (Factor("R", 3),),
    "T3": (Factor("T", 3),),
    "Q3": (Factor("Q", 1),),
    # D1 candidate geometries at d = 12
    "E12": (Factor("R", 12),),
    "M04": (Factor("R", 8), Factor("T", 4)),
    "M08": (Factor("R", 4), Factor("T", 8)),
    "T12": (Factor("T", 12),),
    "Q12": (Factor("Q", 4),),
}


class ProductGroup:
    """Orthogonal product of Euclidean, circle and SU(2) factors."""

    def __init__(self, name):
        self.name = name
        self.factors = tuple(f for f in GROUPS[name] if f.count > 0)
        self.intrinsic_dim = sum(f.intrinsic for f in self.factors)
        self.storage_dim = sum(f.storage for f in self.factors)
        self.feature_dim = sum(f.features for f in self.factors)

    def describe(self):
        return {"name": self.name, "factors": [[f.kind, f.count] for f in self.factors],
                "intrinsic_dim": self.intrinsic_dim, "storage_dim": self.storage_dim,
                "feature_dim": self.feature_dim}

    # -- layout -------------------------------------------------------------
    def split(self, g):
        out, i = [], 0
        for f in self.factors:
            out.append(g[..., i:i + f.storage])
            i += f.storage
        return out

    def split_algebra(self, v):
        out, i = [], 0
        for f in self.factors:
            out.append(v[..., i:i + f.intrinsic])
            i += f.intrinsic
        return out

    @staticmethod
    def quaternions(part):
        return part.reshape(*part.shape[:-1], -1, 4)

    @staticmethod
    def flat(part):
        return part.reshape(*part.shape[:-2], -1)

    # -- group operations ---------------------------------------------------
    def identity(self, shape=(), device="cpu"):
        parts = []
        for f in self.factors:
            if f.kind == "Q":
                q = torch.zeros(*shape, f.count, 4, dtype=F64, device=device)
                q[..., 0] = 1.0
                parts.append(self.flat(q))
            else:
                parts.append(torch.zeros(*shape, f.count, dtype=F64, device=device))
        return torch.cat(parts, -1)

    def multiply(self, g, h):
        parts = []
        for f, a, b in zip(self.factors, self.split(g), self.split(h)):
            if f.kind == "R":
                parts.append(a + b)
            elif f.kind == "T":
                parts.append(torch.remainder(a + b, 1.0))
            else:
                q, _ = qnormalize(qmul(self.quaternions(a), self.quaternions(b)))
                parts.append(self.flat(q))
        return torch.cat(parts, -1)

    def inverse(self, g):
        parts = []
        for f, a in zip(self.factors, self.split(g)):
            if f.kind == "R":
                parts.append(-a)
            elif f.kind == "T":
                parts.append(torch.remainder(-a, 1.0))
            else:
                parts.append(self.flat(qinv(self.quaternions(a))))
        return torch.cat(parts, -1)

    def exp(self, v):
        parts = []
        for f, a in zip(self.factors, self.split_algebra(v)):
            if f.kind == "R":
                parts.append(a)
            elif f.kind == "T":
                parts.append(torch.remainder(a, 1.0))
            else:
                parts.append(self.flat(qexp(a.reshape(*a.shape[:-1], -1, 3))))
        return torch.cat(parts, -1)

    def right_apply(self, g, v):
        """g exp(v), returning the element and the largest quaternion norm correction."""
        parts, correction = [], 0.0
        for f, a, b in zip(self.factors, self.split(g), self.split_algebra(v)):
            if f.kind == "R":
                parts.append(a + b)
            elif f.kind == "T":
                parts.append(torch.remainder(a + b, 1.0))
            else:
                product = qmul(self.quaternions(a), qexp(b.reshape(*b.shape[:-1], -1, 3)))
                q, c = qnormalize(product)
                correction = max(correction, c)
                parts.append(self.flat(q))
        if correction > NORM_TOLERANCE:
            raise FloatingPointError(f"Quaternion norm drift {correction:.3e} exceeds {NORM_TOLERANCE}")
        return torch.cat(parts, -1), correction

    def features(self, g):
        """Quotient-invariant network features (circle features carry the 1/(2 pi) scale)."""
        parts = []
        for f, a in zip(self.factors, self.split(g)):
            if f.kind == "R":
                parts.append(a)
            elif f.kind == "T":
                angle = 2.0 * math.pi * a
                pair = torch.stack([torch.cos(angle), torch.sin(angle)], -1) / (2.0 * math.pi)
                parts.append(pair.reshape(*a.shape[:-1], -1))
            else:
                parts.append(a)
        return torch.cat(parts, -1)

    def unit_features(self, g):
        """Unit-scale invariant features for moments: circle (cos, sin) without 1/(2 pi)."""
        parts = []
        for f, a in zip(self.factors, self.split(g)):
            if f.kind == "T":
                angle = 2.0 * math.pi * a
                parts.append(torch.stack([torch.cos(angle), torch.sin(angle)], -1).reshape(*a.shape[:-1], -1))
            else:
                parts.append(a)
        return torch.cat(parts, -1)

    def validate(self, g):
        if not bool(torch.isfinite(g).all()):
            raise FloatingPointError("Nonfinite group element")
        for f, a in zip(self.factors, self.split(g)):
            if f.kind == "T" and bool(((a < 0) | (a >= 1)).any()):
                raise ValueError("Torus phase outside its canonical representative [0, 1)")
            if f.kind == "Q":
                drift = (torch.linalg.vector_norm(self.quaternions(a), dim=-1) - 1.0).abs().max()
                if float(drift) > NORM_TOLERANCE:
                    raise ValueError(f"Quaternion norm drift {float(drift):.3e}")
        return True

    def kinds(self):
        """Per-intrinsic-coordinate factor kind labels, in algebra order."""
        labels = []
        for f in self.factors:
            labels.extend([f.kind] * f.intrinsic)
        return labels
