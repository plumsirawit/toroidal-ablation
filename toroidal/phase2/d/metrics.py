"""Distribution discrepancies used by D0: unbiased Gaussian-RBF MMD^2 and moment checks."""

import math

import numpy as np
import torch


def median_bandwidth(reference, limit=4000):
    """Median pairwise Euclidean distance among the first `limit` reference points."""
    x = reference[:limit].to(torch.float64)
    d = torch.cdist(x, x)
    upper = d[torch.triu(torch.ones_like(d, dtype=torch.bool), diagonal=1)]
    return float(upper.median())


def _kernel_sum(a, b, bandwidths, exclude_diagonal, chunk=2048):
    total = 0.0
    for start in range(0, a.shape[0], chunk):
        block = a[start:start + chunk]
        d2 = torch.cdist(block, b).pow(2)
        values = sum(torch.exp(-d2 / (2.0 * h * h)) for h in bandwidths) / len(bandwidths)
        if exclude_diagonal:
            rows = torch.arange(block.shape[0], device=a.device)
            values[rows, rows + start] = 0.0
        total += float(values.sum())
    return total


def mmd2_unbiased(x, y, bandwidths):
    """Unbiased MMD^2 with the average of Gaussian RBF kernels; negative values are kept."""
    x = x.to(torch.float64)
    y = y.to(torch.float64)
    n, m = x.shape[0], y.shape[0]
    kxx = _kernel_sum(x, x, bandwidths, True) / (n * (n - 1))
    kyy = _kernel_sum(y, y, bandwidths, True) / (m * (m - 1))
    kxy = _kernel_sum(x, y, bandwidths, False) / (n * m)
    return kxx + kyy - 2.0 * kxy


def moment_features(f):
    """Feature means and upper-triangular second moments, per sample."""
    f = f.to(torch.float64)
    i, j = torch.triu_indices(f.shape[1], f.shape[1])
    return torch.cat([f, f[:, i] * f[:, j]], -1)


def moment_comparison(sample, reference, floor=0.02, multiple=5.0):
    """Compare per-moment means; tolerance is max(multiple * SE, floor) with SE from both samples."""
    a, b = moment_features(sample), moment_features(reference)
    diff = a.mean(0) - b.mean(0)
    se = torch.sqrt(a.var(0) / a.shape[0] + b.var(0) / b.shape[0])
    tolerance = torch.clamp(multiple * se, min=floor)
    ratio = diff.abs() / tolerance
    return {"moments": int(diff.numel()), "max_abs_error": float(diff.abs().max()),
            "max_error_over_tolerance": float(ratio.max()), "passed": bool((ratio <= 1.0).all())}
