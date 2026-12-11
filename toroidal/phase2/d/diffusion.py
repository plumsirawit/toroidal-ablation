"""Frozen schedules, exact forward transitions, scaled DSM targets and the reverse SDE.

Normalized time u is shared by all factors; each factor keeps its own rate:

* Euclidean OU: dX = -(lambda/2) X du + sqrt(lambda) dW.
* Torus: Brownian time t = a_T u. SU(2): Brownian time t = a_Q u.

DSM weights are w_R(u) = sigma^2(u) and w_f(u) = a_f u on compact factors. The network
predicts sqrt(w) * score, and the scaled target is sqrt(w) * conditional score.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from . import kernels as K
from .groups import F64, ProductGroup, qangle_axis, qexp, qinv, qmul, qnormalize


@dataclass(frozen=True)
class Schedule:
    torus_rate: float = 0.6     # a_T, squared turns per normalized time
    su2_rate: float = 10.0      # a_Q, squared round-sphere length per normalized time
    ou_rate: float = 16.0       # lambda
    epsilon: float = 1e-3
    steps: int = 256

    def grid(self, steps=None):
        """u_j = eps + (1 - eps) (j/N)^2, j = 0..N (FP64 numpy array)."""
        n = self.steps if steps is None else steps
        j = np.arange(n + 1, dtype=np.float64)
        return self.epsilon + (1.0 - self.epsilon) * (j / n) ** 2

    def sampler_grid(self, nfe):
        """The 64/128-step samplers use every 4th/2nd main grid point; 512 uses the refined grid."""
        main = self.grid()
        if nfe == self.steps:
            return main
        if self.steps % nfe == 0:
            return main[:: self.steps // nfe]
        if nfe % self.steps == 0:
            return self.grid(nfe)
        raise ValueError(f"Unsupported number of function evaluations {nfe}")

    def describe(self):
        return {"torus_rate": self.torus_rate, "su2_rate": self.su2_rate, "ou_rate": self.ou_rate,
                "epsilon": self.epsilon, "steps": self.steps,
                "grid": "u_j = eps + (1 - eps) (j/N)^2", "training_time": "uniform over main grid indices"}

    def rate(self, kind):
        return {"T": self.torus_rate, "Q": self.su2_rate}[kind]

    def weight(self, kind, u):
        """DSM weight per factor kind at normalized times u (tensor)."""
        if kind == "R":
            return K.ou_variance(u, self.ou_rate)
        return self.rate(kind) * u


SCHEDULE = Schedule()


class Diffusion:
    """Forward transitions, conditional scores and the reverse step for one product group."""

    def __init__(self, group, schedule=SCHEDULE, device="cpu", table_nodes=4097):
        self.group = group if isinstance(group, ProductGroup) else ProductGroup(group)
        self.schedule = schedule
        self.device = torch.device(device)
        self.u = torch.from_numpy(schedule.grid()).to(self.device)
        self.has_su2 = any(f.kind == "Q" for f in self.group.factors)
        self.table = K.RadialTable(schedule.su2_rate * schedule.grid(), nodes=table_nodes) if self.has_su2 else None
        if self.table is not None and self.table.integration_error() > 1e-6:
            raise FloatingPointError("SU(2) radial table integration error exceeds 1e-6")
        self._images = K.torus_image_count(schedule.torus_rate * 1.0)

    # -- noise --------------------------------------------------------------
    def draw_noise(self, batch, generator, uniform_slots=None):
        """Matched standard normals of intrinsic shape, plus one uniform per SU(2) copy.

        Drawn on the CPU generator in FP64 so that the stream is backend independent.
        For SU(2) the normal block supplies a uniformly distributed axis. `uniform_slots`
        fixes how many uniforms are drawn per example, so arms with different numbers
        of SU(2) copies consume the stream identically (D1 uses 4). D0 used max(copies, 1).
        """
        normals = torch.randn(batch, self.group.intrinsic_dim, dtype=F64, generator=generator)
        copies = sum(f.count for f in self.group.factors if f.kind == "Q")
        slots = max(copies, 1) if uniform_slots is None else uniform_slots
        if slots < copies:
            raise ValueError("Too few uniform slots for the SU(2) copies")
        uniforms = torch.rand(batch, slots, dtype=F64, generator=generator)[:, :copies]
        return normals.to(self.device), uniforms.to(self.device)

    # -- forward transition and scaled conditional-score targets ------------
    def forward(self, g0, index, normals, uniforms):
        """Exact sample g_u ~ P(g_u | g_0) at grid indices `index`, with scaled DSM targets.

        Returns (g_u, scaled_target, u). The scaled target is sqrt(w_f(u)) times the exact
        conditional score of the corresponding factor in the left-trivialized basis.
        """
        u = self.u[index]
        parts, targets = [], []
        quaternion_column = 0
        for f, a, xi in zip(self.group.factors, self.group.split(g0), self.group.split_algebra(normals)):
            if f.kind == "R":
                m = K.ou_mean_scale(u, self.schedule.ou_rate).unsqueeze(-1)
                sd = torch.sqrt(K.ou_variance(u, self.schedule.ou_rate)).unsqueeze(-1)
                xu = m * a + sd * xi
                parts.append(xu)
                targets.append(-(xu - m * a) / sd)            # sigma * (-(x_u - m x_0)/sigma^2)
            elif f.kind == "T":
                t = (self.schedule.torus_rate * u).unsqueeze(-1).expand_as(a)
                vu = torch.remainder(a + torch.sqrt(t) * xi, 1.0)
                delta = K.wrap_centered(vu - a)
                _, score = K.torus_log_kernel_and_score(delta, t, images=self._images)
                parts.append(vu)
                targets.append(torch.sqrt(t) * score)
            else:
                q0 = self.group.quaternions(a)                  # (B, n, 4)
                n = f.count
                uni = uniforms[:, quaternion_column:quaternion_column + n]
                quaternion_column += n
                theta = self.table.sample(index.unsqueeze(-1).expand(-1, n), uni)
                normals3 = xi.reshape(*xi.shape[:-1], n, 3)
                axis = normals3 / torch.linalg.vector_norm(normals3, dim=-1, keepdim=True)
                r = torch.cat([torch.cos(theta).unsqueeze(-1), torch.sin(theta).unsqueeze(-1) * axis], -1)
                qu = qmul(q0, r)
                qu = qu / torch.linalg.vector_norm(qu, dim=-1, keepdim=True)
                t = (self.schedule.su2_rate * u).unsqueeze(-1).expand_as(theta)
                _, radial = K.su2_log_kernel_and_score(theta, t)
                parts.append(self.group.flat(qu))
                targets.append(self.group.flat(torch.sqrt(t).unsqueeze(-1) * radial.unsqueeze(-1) * axis))
        return torch.cat(parts, -1), torch.cat(targets, -1), u

    def conditional_score(self, g0, gu, u):
        """Unscaled exact conditional score of P(g_u | g_0) at normalized times u (tensor)."""
        out = []
        for f, a, b in zip(self.group.factors, self.group.split(g0), self.group.split(gu)):
            if f.kind == "R":
                m = K.ou_mean_scale(u, self.schedule.ou_rate).unsqueeze(-1)
                var = K.ou_variance(u, self.schedule.ou_rate).unsqueeze(-1)
                out.append(-(b - m * a) / var)
            elif f.kind == "T":
                t = (self.schedule.torus_rate * u).unsqueeze(-1).expand_as(a)
                _, score = K.torus_log_kernel_and_score(K.wrap_centered(b - a), t)
                out.append(score)
            else:
                r = qmul(qinv(self.group.quaternions(a)), self.group.quaternions(b))
                theta, axis = qangle_axis(r)
                t = (self.schedule.su2_rate * u).unsqueeze(-1).expand_as(theta)
                _, radial = K.su2_log_kernel_and_score(theta, t)
                out.append(self.group.flat(radial.unsqueeze(-1) * axis))
        return torch.cat(out, -1)

    def sqrt_weights(self, u):
        """sqrt(w_f(u)) for every intrinsic coordinate; u has shape (B,)."""
        columns = []
        for f in self.group.factors:
            w = self.schedule.weight(f.kind, u)
            columns.append(torch.sqrt(w).unsqueeze(-1).expand(-1, f.intrinsic))
        return torch.cat(columns, -1)

    # -- priors -------------------------------------------------------------
    def prior(self, batch, generator):
        """OU reference N(0, I) on Euclidean factors and Haar on compact factors."""
        parts = []
        for f in self.group.factors:
            if f.kind == "R":
                parts.append(torch.randn(batch, f.count, dtype=F64, generator=generator))
            elif f.kind == "T":
                parts.append(torch.rand(batch, f.count, dtype=F64, generator=generator))
            else:
                while True:
                    q = torch.randn(batch, f.count, 4, dtype=F64, generator=generator)
                    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
                    if bool((norm > 1e-12).all()):
                        break
                parts.append(self.group.flat(q / norm))
        return torch.cat(parts, -1).to(self.device)

    def prior_bounds(self):
        """Terminal prior discrepancy bounds at u = 1 for the full product."""
        bounds = {}
        torus = sum(f.count for f in self.group.factors if f.kind == "T")
        su2 = sum(f.count for f in self.group.factors if f.kind == "Q")
        if torus:
            bounds["torus_tv_bound"] = K.torus_tv_bound(self.schedule.torus_rate, torus)
        if su2:
            bounds["su2_tv_bound"] = K.su2_tv_bound(self.schedule.su2_rate, su2)
        bounds["compact_total_tv_bound"] = bounds.get("torus_tv_bound", 0.0) + bounds.get("su2_tv_bound", 0.0)
        return bounds

    # -- reverse SDE --------------------------------------------------------
    def reverse_step(self, g, u, delta, score, normals):
        """One exponential-Euler reverse step from u to u - delta using the unscaled score.

        Compact: g exp(a delta s + sqrt(a delta) xi).
        OU:      x + delta ((lambda/2) x + lambda s) + sqrt(lambda delta) xi.
        All factors use the score at the current, pre-update full state.
        """
        parts, correction = [], 0.0
        for f, a, s, xi in zip(self.group.factors, self.group.split(g), self.group.split_algebra(score),
                               self.group.split_algebra(normals)):
            if f.kind == "R":
                lam = self.schedule.ou_rate
                parts.append(a + delta * (0.5 * lam * a + lam * s) + math.sqrt(lam * delta) * xi)
            else:
                rate = self.schedule.rate(f.kind)
                increment = rate * delta * s + math.sqrt(rate * delta) * xi
                if f.kind == "T":
                    parts.append(torch.remainder(a + increment, 1.0))
                else:
                    q = self.group.quaternions(a)
                    product = qmul(q, qexp(increment.reshape(*increment.shape[:-1], -1, 3)))
                    product, c = qnormalize(product)
                    correction = max(correction, c)
                    parts.append(self.group.flat(product))
        return torch.cat(parts, -1), correction

    @torch.no_grad()
    def sample(self, score_fn, batch, nfe, generator, start=None):
        """Run the reverse SDE on the nfe-step grid from the prior (or a supplied start).

        score_fn(g, u_scalar) returns the unscaled score with shape (batch, intrinsic_dim).
        Fresh noise each step comes from `generator` (CPU, FP64).
        Returns the state at u = eps and the largest quaternion norm correction.
        """
        grid = self.schedule.sampler_grid(nfe)
        g = self.prior(batch, generator) if start is None else start
        largest = 0.0
        for j in range(len(grid) - 1, 0, -1):
            u, delta = float(grid[j]), float(grid[j] - grid[j - 1])
            score = score_fn(g, u)
            normals = torch.randn(batch, self.group.intrinsic_dim, dtype=F64, generator=generator).to(self.device)
            g, c = self.reverse_step(g, u, delta, score, normals)
            largest = max(largest, c)
        if largest > 1e-9:
            raise FloatingPointError(f"Quaternion norm correction {largest:.3e} during sampling")
        return g, largest
