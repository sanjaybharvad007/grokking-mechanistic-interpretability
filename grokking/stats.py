"""Small-sample statistics for comparing runs across seeds."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(values, level: float = 0.95, n_resamples: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, lower, upper): percentile bootstrap confidence interval for the mean.

    With a handful of seeds the interval is wide and should be: it is reported
    so that nobody reads a difference between two means as more than it is.
    """
    x = np.asarray(list(values), dtype=float)
    if len(x) == 0:
        raise ValueError("no values")
    if len(x) == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(x.mean()), float(lo), float(hi)


def summarise(values) -> dict:
    x = np.asarray(list(values), dtype=float)
    mean, lo, hi = bootstrap_ci(x)
    return {"n": int(len(x)), "mean": mean, "ci_low": lo, "ci_high": hi, "min": float(x.min()), "max": float(x.max()),
            "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0}
