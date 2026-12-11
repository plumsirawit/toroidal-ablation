"""D0 synthetic three-component mixtures on R^3, T^3 and SU(2) with analytic marginal scores.

Components (equal weights):
* R3: N(mu_i, 0.04 I) with mu = (-1,0,0), (1,0,0), (0,1,0). Under OU the marginal component is
  N(m mu_i, (0.04 m^2 + sigma^2) I).
* T3: heat kernels at time tau = 0.005 centered at the given phases; after time u the
  component time is tau + a_T u.
* Q3: heat kernels at time tau = 0.08 centered at exp(0), exp(1.4 e_x), exp(1.4 e_y); after
  time u the component time is tau + a_Q u.

The marginal score is the responsibility-weighted average of component scores.
"""

import math

import torch

from . import kernels as K
from .diffusion import SCHEDULE
from .groups import F64, ProductGroup, qangle_axis, qexp, qinv, qmul


R3_CENTERS = ((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
R3_VARIANCE = 0.04
T3_CENTERS = ((0.12, 0.22, 0.32), (0.62, 0.72, 0.82), (0.90, 0.10, 0.55))
T3_TAU = 0.005
Q3_GENERATORS = ((0.0, 0.0, 0.0), (1.4, 0.0, 0.0), (0.0, 1.4, 0.0))
Q3_TAU = 0.08


def describe():
    return {"R3": {"centers": R3_CENTERS, "variance": R3_VARIANCE},
            "T3": {"centers_turns": T3_CENTERS, "tau": T3_TAU},
            "Q3": {"centers_exp_of": Q3_GENERATORS, "tau": Q3_TAU},
            "weights": "equal (1/3 each)"}


class Mixture:
    def __init__(self, name, schedule=SCHEDULE, device="cpu"):
        if name not in ("R3", "T3", "Q3"):
            raise ValueError(name)
        self.name = name
        self.schedule = schedule
        self.device = torch.device(device)
        self.group = ProductGroup(name)
        if name == "R3":
            self.centers = torch.tensor(R3_CENTERS, dtype=F64, device=self.device)
        elif name == "T3":
            self.centers = torch.tensor(T3_CENTERS, dtype=F64, device=self.device)
        else:
            self.centers = qexp(torch.tensor(Q3_GENERATORS, dtype=F64)).to(self.device)
            eps, a = schedule.epsilon, schedule.su2_rate
            # Data time, target time at eps and true marginal at u = 1 (diagnostic start).
            self.table_times = (Q3_TAU, Q3_TAU + a * eps, Q3_TAU + a * 1.0)
            self.table = K.RadialTable(self.table_times)

    # -- sampling -----------------------------------------------------------
    def sample(self, n, generator, u=0.0):
        """Exact samples of the marginal at normalized time u in {0, eps, 1}.

        u = 0 is the data law. All randomness comes from the given CPU generator.
        """
        component = torch.randint(0, 3, (n,), generator=generator)
        if self.name == "R3":
            m = math.exp(-0.5 * self.schedule.ou_rate * u)
            var = R3_VARIANCE * m * m + (-math.expm1(-self.schedule.ou_rate * u))
            xi = torch.randn(n, 3, dtype=F64, generator=generator)
            return (m * self.centers[component.to(self.device)] + math.sqrt(var) * xi.to(self.device))
        if self.name == "T3":
            t = T3_TAU + self.schedule.torus_rate * u
            xi = torch.randn(n, 3, dtype=F64, generator=generator)
            return torch.remainder(self.centers[component.to(self.device)] + math.sqrt(t) * xi.to(self.device), 1.0)
        t = Q3_TAU + self.schedule.su2_rate * u
        row = min(range(3), key=lambda i: abs(self.table_times[i] - t))
        if abs(self.table_times[row] - t) > 1e-12:
            raise ValueError("No validated radial table for this marginal time")
        uniform = torch.rand(n, dtype=F64, generator=generator).to(self.device)
        axis = torch.randn(n, 3, dtype=F64, generator=generator).to(self.device)
        axis = axis / axis.norm(dim=-1, keepdim=True)
        theta = self.table.sample(torch.full((n,), row, dtype=torch.long, device=self.device), uniform)
        r = torch.cat([torch.cos(theta)[:, None], torch.sin(theta)[:, None] * axis], -1)
        q = qmul(self.centers[component.to(self.device)], r)
        return q / q.norm(dim=-1, keepdim=True)

    # -- analytic marginal --------------------------------------------------
    def log_components_and_scores(self, g, u):
        """Component log densities (up to a shared constant) and component scores at time u."""
        if self.name == "R3":
            m = math.exp(-0.5 * self.schedule.ou_rate * u)
            var = R3_VARIANCE * m * m + (-math.expm1(-self.schedule.ou_rate * u))
            diff = g[:, None, :] - m * self.centers[None]
            return -(diff * diff).sum(-1) / (2 * var), -diff / var
        if self.name == "T3":
            t = T3_TAU + self.schedule.torus_rate * u
            delta = K.wrap_centered(g[:, None, :] - self.centers[None])
            lk, sc = K.torus_log_kernel_and_score(delta, torch.full_like(delta, t))
            return lk.sum(-1), sc
        t = Q3_TAU + self.schedule.su2_rate * u
        r = qmul(qinv(self.centers)[None].expand(g.shape[0], 3, 4), g[:, None, :].expand(-1, 3, 4))
        theta, axis = qangle_axis(r)
        lk, radial = K.su2_log_kernel_and_score(theta, torch.full_like(theta, t))
        return lk, radial[..., None] * axis

    def score(self, g, u):
        logs, scores = self.log_components_and_scores(g, u)
        weights = torch.softmax(logs, -1)
        return (weights[..., None] * scores).sum(1)
