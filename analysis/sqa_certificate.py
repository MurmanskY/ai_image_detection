"""Finite-sample source-risk certificate for selective QS adaptation."""

import numpy as np


def source_risk_ucb(real_differences, fake_differences, n_generators=3, delta=0.05):
    """Uniform Hoeffding upper bound for equally weighted real/fake Brier risk."""
    real_differences = np.asarray(real_differences, dtype=np.float64)
    fake_differences = np.asarray(fake_differences, dtype=np.float64)
    if real_differences.ndim != 1 or fake_differences.ndim != 1:
        raise ValueError("expected one-dimensional per-sample loss differences")
    if min(len(real_differences), len(fake_differences)) == 0:
        raise ValueError("empty certificate samples")
    if np.any(np.abs(real_differences) > 1) or np.any(np.abs(fake_differences) > 1):
        raise ValueError("bounded loss differences must be in [-1, 1]")
    mean = 0.5 * (real_differences.mean() + fake_differences.mean())
    squared_weight_sum = 0.25 / len(real_differences) + 0.25 / len(fake_differences)
    radius = np.sqrt(squared_weight_sum * np.log(2 * n_generators / delta) / 2)
    return {"mean_difference": float(mean), "radius": float(radius),
            "UCB": float(mean + radius)}


def adaptation_certified(per_generator, delta=0.05):
    rows = [source_risk_ucb(real, fake, len(per_generator), delta)
            for real, fake in per_generator]
    return bool(max(row["UCB"] for row in rows) <= 0), rows
