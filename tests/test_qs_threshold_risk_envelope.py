import numpy as np

from analysis.qs_threshold_risk_envelope import envelope_from_calibration, logit


def test_zero_correction_envelope_contains_calibration_fpr():
    base = np.linspace(-2, 2, 1001)
    result = envelope_from_calibration(base, base, threshold=0.0)
    observed = np.mean(base > 0.0)
    assert result["radius"] == 0.0
    assert result["lower"] <= observed <= result["upper"]


def test_envelope_uses_radius_to_shift_both_thresholds():
    base = np.arange(100, dtype=np.float64)
    adapted = base + 2.0
    result = envelope_from_calibration(base, adapted, threshold=50.0, alpha=0.05, beta=0.05)
    epsilon = np.sqrt(np.log(4 / 0.05) / 200)
    assert result["radius"] == 2.0
    assert np.isclose(result["lower"], max(0.0, 0.47 - 0.05 - 2 * epsilon))
    assert np.isclose(result["upper"], min(1.0, 0.51 + 0.05 + 2 * epsilon))


def test_logit_round_trip_probabilities():
    probabilities = np.array([0.1, 0.5, 0.9])
    logits = logit(probabilities)
    assert np.allclose(1 / (1 + np.exp(-logits)), probabilities)
