import numpy as np
from scipy.integrate import quad

from analysis.safe_evidence import conformal_evalues, merge_evalues, upper_tail_pvalues


def test_split_conformal_pvalues_include_query_and_calibration_ties():
    pvalues = upper_tail_pvalues(np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.4, 0.0]))
    assert np.allclose(pvalues, [0.75, 0.25, 1.0])


def test_uniform_pvalue_evalue_has_unit_expectation():
    integral = quad(lambda p: float(conformal_evalues(p)), 0.0, 1.0, epsabs=1e-8)[0]
    assert np.isclose(integral, 1.0, atol=1e-6)


def test_predictable_convex_merge_preserves_evalue_bound():
    rng = np.random.default_rng(11)
    pvalues = rng.uniform(size=(3, 100000))
    evalues = conformal_evalues(pvalues)
    merged = merge_evalues(evalues, [0.2, 0.3, 0.5])
    assert merged.mean() <= 1.002
    assert np.allclose(merged, 0.2 * evalues[0] + 0.3 * evalues[1] + 0.5 * evalues[2])
