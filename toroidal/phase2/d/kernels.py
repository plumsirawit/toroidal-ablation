"""Exact heat kernels and conditional scores for the Branch D factors.

Every function here evaluates in FP64. The conventions follow PHASE2_BRANCH_D.md:

* Euclidean factors use the variance-preserving OU process with rate lambda.
* T = R/Z has coordinates in turns, a circumference-one metric and generator Delta/2
  in Brownian time t.
* SU(2) is the unit quaternions with the round unit-radius S^3 metric and
  generator Delta/2 in Brownian time t. The heat kernel is central with respect
  to the normalized Haar measure and depends only on the angle theta in [0, pi],
  where r = (cos theta, n sin theta).

notes/phase2/d/IMPLEMENTATION.md derives the stable SU(2) representations.
"""

import math

import numpy as np
import torch


TWO_PI = 2.0 * math.pi
F64 = torch.float64


# ---------------------------------------------------------------------------
# Euclidean variance-preserving OU process
# ---------------------------------------------------------------------------

def ou_mean_scale(u, rate):
    """m(u) = exp(-rate u / 2)."""
    return torch.exp(-0.5 * rate * u)


def ou_variance(u, rate):
    """sigma^2(u) = 1 - exp(-rate u), computed without cancellation."""
    return -torch.expm1(-rate * u)


def ou_conditional_kl(x0, u, rate):
    """KL(N(m x0, sigma^2 I) || N(0, I)) per example, summed over coordinates."""
    m = ou_mean_scale(u, rate)
    var = ou_variance(u, rate)
    r = x0.shape[-1]
    # var - 1 - log var with var = 1 - e, e = exp(-rate u): -e - log1p(-e).
    e = torch.exp(-rate * u)
    excess = -e - torch.log1p(-e)
    return 0.5 * (m * m * (x0 * x0).sum(-1) + r * excess)


# ---------------------------------------------------------------------------
# Circle T = R/Z (turns)
# ---------------------------------------------------------------------------

TORUS_TAIL_LOG = 60.0  # omitted image terms are below exp(-60) relative to the dominant term


def torus_image_count(t_max):
    """Number of images N on each side so that |delta + n| >= N + 1/2 terms are negligible.

    For |delta| <= 1/2, the dominant image is at least exp(-1/(8t)).
    Omitted images are at most exp(-(N+1/2)^2/(2t)), so we require
    ((N+1/2)^2 - 1/4)/(2t) >= TORUS_TAIL_LOG.
    """
    t_max = float(t_max)
    n = math.ceil(math.sqrt(2.0 * t_max * TORUS_TAIL_LOG + 0.25) - 0.5)
    return max(n, 1)


def torus_truncation_bound(t, images):
    """Upper bound on the relative truncation error of the kernel and of its derivative."""
    t = float(t)
    start = images + 0.5
    ratio = math.exp(-start / t)
    if ratio >= 1.0:
        return math.inf
    # sum_{j>=0} exp(-(start+j)^2/(2t)) <= exp(-start^2/(2t)) / (1 - exp(-start/t))
    kernel_tail = 2.0 * math.exp(-(start * start - 0.25) / (2.0 * t)) / (1.0 - ratio)
    # Derivative terms carry an extra |delta+n|/t <= (start+j)/t; bound the sum crudely by
    # (start + t/start + 1) / t times the geometric envelope (valid for these small tails).
    derivative_tail = kernel_tail * (start + 1.0 + t / start) / t
    return {"kernel": kernel_tail, "score_numerator": derivative_tail}


def wrap_centered(x):
    """Representative of x mod 1 in [-1/2, 1/2)."""
    return x - torch.floor(x + 0.5)


def torus_log_kernel_and_score(delta, t, images=None):
    """log K_t(delta) w.r.t. normalized Haar and d/d delta log K_t, by image summation.

    delta is the centered wrapped difference in [-1/2, 1/2) and t > 0 is Brownian time
    in squared turns. Arguments broadcast.
    """
    delta, t = torch.broadcast_tensors(torch.as_tensor(delta, dtype=F64), torch.as_tensor(t, dtype=F64, device=delta.device if torch.is_tensor(delta) else None))
    if images is None:
        images = torus_image_count(float(t.max()))
    n = torch.arange(-images, images + 1, dtype=F64, device=delta.device)
    x = delta.unsqueeze(-1) + n
    logw = -(x * x) / (2.0 * t.unsqueeze(-1))
    lse = torch.logsumexp(logw, dim=-1)
    log_kernel = -0.5 * torch.log(TWO_PI * t) + lse
    weights = torch.softmax(logw, dim=-1)
    score = -(weights * x).sum(-1) / t
    return log_kernel, score


def torus_fourier_kernel_and_derivative(delta, t, terms=None):
    """Independent Fourier representation 1 + 2 sum exp(-2 pi^2 n^2 t) cos(2 pi n delta)."""
    delta = torch.as_tensor(delta, dtype=F64)
    t = torch.as_tensor(t, dtype=F64)
    if terms is None:
        terms = max(1, math.ceil(math.sqrt(TORUS_TAIL_LOG / (2.0 * math.pi ** 2 * float(t.min())))) + 1)
    n = torch.arange(1, terms + 1, dtype=F64)
    decay = torch.exp(-2.0 * math.pi ** 2 * n * n * t.unsqueeze(-1))
    phase = TWO_PI * n * delta.unsqueeze(-1)
    kernel = 1.0 + 2.0 * (decay * torch.cos(phase)).sum(-1)
    derivative = -2.0 * (decay * TWO_PI * n * torch.sin(phase)).sum(-1)
    return kernel, derivative


def torus_tv_bound(t, factors=1):
    """Fourier bound on sup|K_t - 1| summed over independent circle factors."""
    t = float(t)
    total, n = 0.0, 1
    while True:
        term = 2.0 * math.exp(-2.0 * math.pi ** 2 * n * n * t)
        total += term
        if term < 1e-30 or n > 10000:
            break
        n += 1
    return factors * total


# ---------------------------------------------------------------------------
# SU(2) radial heat kernel
# ---------------------------------------------------------------------------

SU2_CHARACTER_SWITCH = 1.0  # use the character series for t > switch, image sums otherwise
SU2_IMAGE_TERMS = 4         # image pairs; for t <= 1 the omitted terms are below exp(-150)
SU2_CHARACTER_TERMS = 24    # for t >= 1 omitted terms are below 25^4 exp(-24*26/2) ~ 1e-130


def _log_prefactor(t):
    # C = sqrt(2 pi) exp(t/2) / (2 t^(3/2))
    return 0.5 * math.log(TWO_PI) + 0.5 * t - math.log(2.0) - 1.5 * torch.log(t)


def _inv_minus_cot(x):
    """1/x - cot(x) for x in [0, pi/2], stable near zero (series x/3 + x^3/45 + 2x^5/945)."""
    small = x < 1e-3
    xs = torch.where(small, torch.ones_like(x), x)
    direct = 1.0 / xs - torch.cos(xs) / torch.sin(xs)
    x2 = x * x
    series = x * (1.0 / 3.0 + x2 * (1.0 / 45.0 + x2 * (2.0 / 945.0)))
    return torch.where(small, series, direct)


def _log_sinc(x):
    """log(sin x / x) for x in [0, pi/2]."""
    small = x < 1e-4
    xs = torch.where(small, torch.ones_like(x), x)
    direct = torch.log(torch.sin(xs) / xs)
    series = -x * x / 6.0
    return torch.where(small, series, direct)


def _su2_identity_region(theta, t):
    """Image representation paired as k and -k, valid for theta <= pi/2 and t <= 1."""
    log_c = _log_prefactor(t)
    e = torch.zeros_like(theta)
    de = torch.zeros_like(theta)
    for k in range(1, SU2_IMAGE_TERMS + 1):
        a = TWO_PI * k
        b = a * theta / t
        base = -(a * a) / (2.0 * t)
        p = torch.exp(base + b)  # w e^b
        q = torch.exp(base - b)  # w e^-b
        small = b < 1e-2
        bs = torch.where(small, torch.ones_like(b), b)
        w = torch.exp(base)
        # w * sinh(b)/b
        w_shc = torch.where(small, w * (1.0 + b * b / 6.0 + b ** 4 / 120.0), (p - q) / (2.0 * bs))
        # w * d/db [sinh(b)/b] = w (b cosh b - sinh b)/b^2
        w_dshc = torch.where(small, w * (b / 3.0 + b ** 3 / 30.0 + b ** 5 / 840.0),
                             (bs * (p + q) / 2.0 - (p - q) / 2.0) / (bs * bs))
        e = e + (p + q) - (2.0 * a * a / t) * w_shc
        de = de + (a / t) * ((p - q) - (2.0 * a * a / t) * w_dshc)
    one_plus_e = 1.0 + e
    if bool((one_plus_e <= 0).any()):
        raise FloatingPointError("Nonpositive SU(2) image correction in identity region")
    log_kernel = log_c - theta * theta / (2.0 * t) + torch.log1p(e) - _log_sinc(theta)
    score = -theta / t + de / one_plus_e + _inv_minus_cot(theta)
    return log_kernel, score


def _phi(q):
    """(1 - exp(-q))/q with phi(0) = 1."""
    small = q < 1e-2
    qs = torch.where(small, torch.ones_like(q), q)
    return torch.where(small, 1.0 - q / 2.0 + q * q / 6.0 - q ** 3 / 24.0, -torch.expm1(-qs) / qs)


def _dphi(q):
    """d/dq (1 - exp(-q))/q."""
    small = q < 1e-2
    qs = torch.where(small, torch.ones_like(q), q)
    direct = -(-torch.expm1(-qs) - qs * torch.exp(-qs)) / (qs * qs)
    series = -0.5 + q / 3.0 - q * q / 8.0 + q ** 3 / 30.0
    return torch.where(small, series, direct)


def _su2_antipode_region(theta, t):
    """Image representation paired around pi, valid for theta >= pi/2 and t <= 1."""
    s = math.pi - theta
    log_c = _log_prefactor(t)
    logs, slopes = [], []
    for m in range(SU2_IMAGE_TERMS):
        c = math.pi * (2 * m + 1)
        q = 2.0 * c * s / t
        beta = (2.0 * c * c / t) * _phi(q) - 1.0 - torch.exp(-q)
        dbeta = (2.0 * c / t) * ((2.0 * c * c / t) * _dphi(q) + torch.exp(-q))
        if bool((beta <= 0).any()):
            raise FloatingPointError("Nonpositive SU(2) paired image term in antipode region")
        logs.append(-(c - s) ** 2 / (2.0 * t) + torch.log(beta))
        slopes.append((c - s) / t + dbeta / beta)
    logs = torch.stack(logs, -1)
    slopes = torch.stack(slopes, -1)
    lse = torch.logsumexp(logs, -1)
    weights = torch.softmax(logs, -1)
    log_kernel = log_c + lse - _log_sinc(s)
    d_ds = (weights * slopes).sum(-1) + _inv_minus_cot(s)
    return log_kernel, -d_ds


def _su2_character(theta, t, terms=SU2_CHARACTER_TERMS):
    """Character series with Chebyshev recurrences; returns log K and dlogK/dtheta."""
    x = torch.cos(theta)
    sin = torch.sin(theta)
    u_prev, u_cur = torch.ones_like(x), 2.0 * x
    du_prev, du_cur = torch.zeros_like(x), 2.0 * torch.ones_like(x)
    kernel = torch.ones_like(x)              # j = 0 term
    dkernel_dx = torch.zeros_like(x)
    for j in range(1, terms + 1):
        coefficient = (j + 1) * torch.exp(-j * (j + 2) * t / 2.0)
        kernel = kernel + coefficient * u_cur
        dkernel_dx = dkernel_dx + coefficient * du_cur
        u_next = 2.0 * x * u_cur - u_prev
        du_next = 2.0 * u_cur + 2.0 * x * du_cur - du_prev
        u_prev, u_cur = u_cur, u_next
        du_prev, du_cur = du_cur, du_next
    if bool((kernel <= 0).any()):
        raise FloatingPointError("Nonpositive SU(2) character-series kernel")
    return torch.log(kernel), -sin * dkernel_dx / kernel


def su2_log_kernel_and_score(theta, t):
    """log K_t(theta) w.r.t. normalized Haar and K'_t(theta)/K_t(theta).

    theta in [0, pi], t > 0, broadcastable FP64 tensors. The score is zero at both endpoints.
    """
    theta = torch.as_tensor(theta, dtype=F64)
    t = torch.as_tensor(t, dtype=F64, device=theta.device)
    theta, t = torch.broadcast_tensors(theta, t)
    shape = theta.shape
    theta, t = theta.reshape(-1), t.reshape(-1)
    log_kernel = torch.empty_like(theta)
    score = torch.empty_like(theta)
    character = t > SU2_CHARACTER_SWITCH
    lower = (~character) & (theta <= math.pi / 2)
    upper = (~character) & (theta > math.pi / 2)
    for mask, function in ((character, _su2_character), (lower, _su2_identity_region),
                           (upper, _su2_antipode_region)):
        if bool(mask.any()):
            lk, sc = function(theta[mask], t[mask])
            log_kernel[mask] = lk
            score[mask] = sc
    return log_kernel.reshape(shape), score.reshape(shape)


def su2_character_moment(j, t):
    """E[chi_j(r)/(j+1)] under the heat law at Brownian time t."""
    return math.exp(-j * (j + 2) * t / 2.0)


def su2_tv_bound(t, factors=1):
    """sup|K_t - 1| <= sum_{j>=1} (j+1)^2 exp(-j(j+2)t/2), summed over factors."""
    t = float(t)
    total, j = 0.0, 1
    while True:
        term = (j + 1) ** 2 * math.exp(-j * (j + 2) * t / 2.0)
        total += term
        if (term < 1e-30 and j > 3) or j > 100000:
            break
        j += 1
    return factors * total


def su2_character_cdf(theta, t, terms):
    """Independent analytic radial CDF from term-wise integration of the character series.

    F(theta) = (theta - sin(2 theta)/2)/pi
             + sum_{j>=1} (j+1) e^{-j(j+2)t/2} (sin(j theta)/j - sin((j+2) theta)/(j+2)) / pi.
    """
    theta = np.asarray(theta, dtype=np.float64)
    total = (theta - np.sin(2.0 * theta) / 2.0) / math.pi
    for j in range(1, terms + 1):
        coefficient = (j + 1) * math.exp(-j * (j + 2) * t / 2.0)
        if coefficient < 1e-40:
            break
        total = total + coefficient * (np.sin(j * theta) / j - np.sin((j + 2) * theta) / (j + 2)) / math.pi
    return total


def su2_character_terms_needed(t, tolerance=1e-16):
    """Smallest J with sum_{j>J} (j+1) e^{-j(j+2)t/2} * 2/pi * 2 below tolerance (CDF tail)."""
    j = 1
    while (j + 1) * math.exp(-j * (j + 2) * t / 2.0) > tolerance * 1e-3:
        j += 1
    return j + 2


# ---------------------------------------------------------------------------
# SU(2) radial CDF tables
# ---------------------------------------------------------------------------

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(12)


def su2_log_radial_density(theta, t):
    """log f_t(theta) = log((2/pi) sin^2 theta K_t(theta)); -inf at the endpoints."""
    log_kernel, _ = su2_log_kernel_and_score(theta, t)
    return math.log(2.0 / math.pi) + 2.0 * torch.log(torch.sin(theta)) + log_kernel


class RadialTable:
    """FP64 radial CDF table of f_t on a uniform theta grid for a set of Brownian times.

    Cell integrals use 12-point Gauss-Legendre quadrature of the stable density.
    Sampling inverts the piecewise-linear CDF (piecewise-constant density in each cell),
    which is monotone. The table is independent of any dataset.
    """

    VERSION = "su2-radial-cdf-v1"

    def __init__(self, times, nodes=4097):
        self.times = np.asarray(times, dtype=np.float64)
        self.nodes = int(nodes)
        theta = np.linspace(0.0, math.pi, self.nodes)
        h = theta[1] - theta[0]
        points = (theta[:-1, None] + h * (_GL_NODES[None, :] + 1.0) / 2.0).reshape(-1)
        weights = np.tile(_GL_WEIGHTS * h / 2.0, self.nodes - 1)
        cdf = np.zeros((len(self.times), self.nodes))
        mass = np.zeros(len(self.times))
        theta_t = torch.from_numpy(points)
        for i, time in enumerate(self.times):
            density = torch.exp(su2_log_radial_density(theta_t, torch.tensor(time, dtype=F64))).numpy()
            cells = (density * weights).reshape(self.nodes - 1, -1).sum(-1)
            running = np.concatenate([[0.0], np.cumsum(cells)])
            mass[i] = running[-1]
            cdf[i] = running / running[-1]
        self.theta = theta
        self.cdf = cdf
        self.mass = mass
        self._torch = {}

    def integration_error(self):
        return float(np.abs(self.mass - 1.0).max())

    def metadata(self):
        import hashlib
        check = hashlib.sha256()
        check.update(self.VERSION.encode())
        check.update(self.times.astype("<f8").tobytes())
        check.update(self.cdf.astype("<f8").tobytes())
        return {"version": self.VERSION, "nodes": self.nodes, "times": len(self.times),
                "t_min": float(self.times.min()), "t_max": float(self.times.max()),
                "quadrature": "12-point Gauss-Legendre per cell, FP64",
                "integration_error_max": self.integration_error(),
                "image_terms": SU2_IMAGE_TERMS, "character_terms": SU2_CHARACTER_TERMS,
                "character_switch_t": SU2_CHARACTER_SWITCH, "sha256": check.hexdigest()}

    def tensors(self, device):
        key = str(device)
        if key not in self._torch:
            self._torch[key] = torch.from_numpy(self.cdf).to(device)
        return self._torch[key]

    def sample(self, index, uniform):
        """Invert the CDF of table row(s) `index` at uniforms in [0, 1)."""
        device = uniform.device
        cdf = self.tensors(device)
        rows = cdf[index]                     # (..., nodes)
        cell = torch.searchsorted(rows, uniform.unsqueeze(-1).contiguous(), right=True).squeeze(-1) - 1
        cell = cell.clamp(0, self.nodes - 2)
        lo = torch.gather(rows, -1, cell.unsqueeze(-1)).squeeze(-1)
        hi = torch.gather(rows, -1, (cell + 1).unsqueeze(-1)).squeeze(-1)
        width = hi - lo
        fraction = torch.where(width > 0, (uniform - lo) / torch.where(width > 0, width, torch.ones_like(width)),
                               torch.full_like(uniform, 0.5))
        h = math.pi / (self.nodes - 1)
        return (cell.to(F64) + fraction.clamp(0.0, 1.0)) * h
