import numpy as np

from analysis import dart_cycle_full_paired_p2 as p2
from analysis.carf_p0 import conformal_tau


def test_operating_metrics_include_fn_and_one_sided_fpr_upper():
    y = np.array([0] * 300 + [1] * 100)
    scores = np.concatenate([np.linspace(-1, 1, 300), np.linspace(-0.5, 1.5, 100)])
    cal = np.linspace(-1, 1, 200)
    tau = conformal_tau(cal)
    metrics = p2.add_operating_metrics(y, scores, tau)
    expected_fn = int((scores[300:] <= tau).sum())
    assert metrics["false_negatives"] == expected_fn
    assert np.isclose(metrics["TPR_at_conformal_threshold"], 1 - expected_fn / 100)
    assert 0 <= metrics["FPR_one_sided_95_upper"] <= 1


def test_archive_pair_preserves_identical_tests_and_models(tmp_path, monkeypatch):
    monkeypatch.setattr(p2, "OUT", str(tmp_path))
    y = np.array([0] * 300 + [1] * 100)
    cal = np.linspace(-1, 1, 200)
    full = {"y": y, "models": np.array(["a", "b"]),
            "max_test": np.linspace(-1, 1, 400), "max_cal": cal,
            "max_threshold": conformal_tau(cal)}
    raw = {"y": y, "models": np.array(["a", "b"]),
           "test": np.linspace(-0.5, 1.5, 400), "cal": cal + 0.1,
           "threshold": conformal_tau(cal + 0.1)}
    metrics = p2.archive_pair("Infinity", 0, full, raw)
    saved = np.load(p2.unified_score_path("Infinity", 0))
    assert np.array_equal(saved["y"], y)
    assert np.array_equal(saved["models"], full["models"])
    assert set(metrics) == set(p2.METHODS)
    assert metrics["full_dart"]["false_negatives"] + metrics["raw_cycle_residual"]["false_negatives"] >= 0
