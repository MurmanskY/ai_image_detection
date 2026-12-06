"""Split-calibrated forensic e-values and predictable convex merging."""

import numpy as np


def upper_tail_pvalues(calibration, scores):
    calibration = np.asarray(calibration, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if calibration.ndim != 1 or len(calibration) == 0:
        raise ValueError("calibration must be a non-empty one-dimensional array")
    exceed = (calibration[None, :] >= scores[..., None]).sum(axis=-1)
    return (1.0 + exceed) / (len(calibration) + 1.0)


def conformal_evalues(pvalues, exponent=0.5):
    if not 0 < exponent < 1:
        raise ValueError("exponent must be in (0, 1)")
    pvalues = np.asarray(pvalues, dtype=np.float64)
    if np.any((pvalues <= 0) | (pvalues > 1)):
        raise ValueError("p-values must be in (0, 1]")
    return (1.0 - exponent) * pvalues**(-exponent)


def merge_evalues(evalues, weights):
    evalues = np.asarray(evalues, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or len(weights) != len(evalues):
        raise ValueError("weights must match the expert dimension")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("weights must be nonnegative and sum to one")
    return np.tensordot(weights, evalues, axes=1)
