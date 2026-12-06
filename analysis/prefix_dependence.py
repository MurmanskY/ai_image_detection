"""Prefix-adjusted serial dependence diagnostics."""

import numpy as np


def lag1_abs_correlation(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 3:
        raise ValueError("expected sequences of length at least three")
    left = values[:, :-1] - values[:, :-1].mean(axis=1, keepdims=True)
    right = values[:, 1:] - values[:, 1:].mean(axis=1, keepdims=True)
    numerator = (left * right).sum(axis=1)
    denominator = np.sqrt((left * left).sum(axis=1) * (right * right).sum(axis=1))
    correlation = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return np.abs(correlation)
