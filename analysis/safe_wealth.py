"""Robust log-wealth learning for two split-calibrated forensic experts."""

import numpy as np


def robust_wealth_weight(evalues, grid=None):
    """Maximize the worst-source-generator mean log merged e-value.

    evalues has shape (2 experts, G source generators, N samples).
    Ties are resolved toward equal weights and then toward the smaller grid point.
    """
    evalues = np.asarray(evalues, dtype=np.float64)
    if evalues.ndim != 3 or evalues.shape[0] != 2 or np.any(evalues <= 0):
        raise ValueError("expected two positive e-value arrays per source generator")
    grid = np.linspace(0, 1, 101) if grid is None else np.asarray(grid, dtype=np.float64)
    if grid.ndim != 1 or np.any((grid < 0) | (grid > 1)):
        raise ValueError("invalid weight grid")
    merged = grid[:, None, None] * evalues[0][None] + (1 - grid[:, None, None]) * evalues[1][None]
    wealth = np.log(merged).mean(axis=2)
    worst = wealth.min(axis=1)
    best = np.max(worst)
    candidates = np.flatnonzero(np.isclose(worst, best, rtol=0, atol=1e-12))
    index = candidates[np.argmin(np.abs(grid[candidates] - 0.5))]
    return {"dou_weight": float(grid[index]), "worst_log_wealth": float(worst[index]),
            "source_log_wealth": wealth[index].tolist()}


def log_wealth_generalization_radius(n, calibration_size, n_grid=101, n_generators=3, delta=0.05):
    """Hoeffding radius for bounded per-sample log wealth across the fixed grid."""
    if min(n, calibration_size, n_grid, n_generators) <= 0 or not 0 < delta < 1:
        raise ValueError("invalid bound parameters")
    value_range = 0.5 * np.log(calibration_size + 1)
    return float(value_range * np.sqrt(np.log(2 * n_grid * n_generators / delta) / (2 * n)))
