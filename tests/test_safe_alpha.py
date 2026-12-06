import numpy as np

from analysis.safe_alpha import optimal_exponent


def test_alpha_exponent_maximizes_rejection_cutoff_on_grid():
    result = optimal_exponent(0.05, 3000)
    grid = np.linspace(0.01, 0.99, 980)
    cutoffs = (0.05 * (1 - grid)) ** (1 / grid)
    assert result["reachable"]
    assert result["p_cutoff"] >= cutoffs.max() - 1e-10
    assert (1 - result["exponent"]) * 3001**result["exponent"] >= 20


def test_alpha_exponent_depends_on_alpha_not_scores():
    loose = optimal_exponent(0.2, 500)
    strict = optimal_exponent(0.05, 500)
    assert loose["exponent"] != strict["exponent"]
    assert loose["p_cutoff"] > strict["p_cutoff"]


def test_unreachable_threshold_is_explicit():
    result = optimal_exponent(0.01, 20)
    assert not result["reachable"]
    assert result["feasible_interval"] is None
