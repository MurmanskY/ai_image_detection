import numpy as np
from sklearn.metrics import roc_auc_score

from analysis.carf_a import paired_boot_macro
from analysis.paired_bootstrap import paired_boot_macro_fast, resampled_auc


def test_vectorized_auc_matches_sklearn_with_ties_and_single_class_rows():
    y = np.array([[0, 0, 1, 1], [0, 0, 0, 0], [0, 1, 1, 1]])
    scores = np.array([[0.2, 0.2, 0.2, 0.4], [1.0, 2.0, 3.0, 4.0], [0.1, 0.1, 0.3, 0.2]])
    actual = resampled_auc(y, scores)
    assert np.isclose(actual[0], roc_auc_score(y[0], scores[0]))
    assert np.isnan(actual[1])
    assert np.isclose(actual[2], roc_auc_score(y[2], scores[2]))


def test_fast_paired_bootstrap_exactly_matches_reference_rng_and_auc():
    rng = np.random.RandomState(5)
    per_gen = {}
    for name in ("a", "b", "c"):
        y = np.array([0] * 12 + [1] * 8)
        per_gen[name] = (y, rng.normal(size=20), rng.normal(size=20))
    expected = paired_boot_macro(per_gen, n_boot=200, seed=91)
    actual = paired_boot_macro_fast(per_gen, n_boot=200, seed=91)
    assert np.isclose(expected[0], actual[0], atol=1e-12, rtol=0)
    assert np.allclose(expected[1], actual[1], atol=1e-12, rtol=0)
