import numpy as np

from analysis.prefix_dependence import lag1_abs_correlation


def test_lag1_dependence_distinguishes_alternating_and_constant_sequences():
    alternating = np.tile(np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]), (2, 1))
    constant = np.ones((2, 6))
    assert np.allclose(lag1_abs_correlation(alternating), 1.0)
    assert np.allclose(lag1_abs_correlation(constant), 0.0)
