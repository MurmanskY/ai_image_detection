"""Risk-adaptive split-conformal e-value exponents."""

import numpy as np
from scipy.optimize import brentq


def optimal_exponent(alpha, calibration_size):
    """Maximize the p-value rejection cutoff using only alpha and calibration size."""
    if not 0 < alpha < 1 or calibration_size < 1:
        raise ValueError("invalid alpha or calibration size")
    tiny = 1e-12
    t = brentq(lambda value: 1 / value + np.log(value) - (1 - np.log(alpha)), tiny, 1 - tiny)
    optimal = 1 - t
    log_maximum = np.log(calibration_size + 1)
    peak = 1 - 1 / log_maximum
    log_attainable = lambda b: np.log1p(-b) + b * log_maximum + np.log(alpha)
    if log_attainable(peak) < 0:
        lower, upper, reachable = None, None, False
    else:
        lower = brentq(log_attainable, 0, peak)
        upper = brentq(log_attainable, peak, 1 - tiny)
        reachable = True
    exponent = optimal if lower is None else float(np.clip(optimal, lower, upper))
    cutoff = float((alpha * (1 - exponent)) ** (1 / exponent))
    return {"exponent": float(exponent), "p_cutoff": cutoff,
            "unconstrained_exponent": float(optimal),
            "feasible_interval": None if lower is None else [float(lower), float(upper)],
            "reachable": bool(reachable and cutoff >= 1 / (calibration_size + 1))}
