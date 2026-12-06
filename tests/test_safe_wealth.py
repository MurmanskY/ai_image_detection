import numpy as np

from analysis.safe_wealth import log_wealth_generalization_radius, robust_wealth_weight


def test_robust_weight_optimizes_worst_generator_not_pooled_mean():
    evalues = np.array([
        [[100.0, 100.0], [1.0, 1.0]],
        [[1.0, 1.0], [2.0, 2.0]],
    ])
    result = robust_wealth_weight(evalues, grid=np.linspace(0, 1, 11))
    assert result["dou_weight"] == 0.1
    assert np.isclose(result["worst_log_wealth"], min(result["source_log_wealth"]))


def test_flat_wealth_returns_equal_weights():
    result = robust_wealth_weight(np.full((2, 3, 10), 2.0))
    assert result["dou_weight"] == 0.5


def test_log_wealth_bound_decreases_with_source_samples():
    small = log_wealth_generalization_radius(100, 500)
    large = log_wealth_generalization_radius(400, 500)
    assert 0 < large < small
