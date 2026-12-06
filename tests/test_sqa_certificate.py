import numpy as np

from analysis.sqa_certificate import adaptation_certified, source_risk_ucb
from analysis.sqa_acdd import brier_difference


def test_source_certificate_is_uniform_and_bounded():
    result = source_risk_ucb(np.zeros(1000), np.zeros(100), n_generators=3)
    assert result["mean_difference"] == 0
    assert result["radius"] > 0 and result["UCB"] > 0


def test_adaptation_requires_every_source_family_to_pass():
    negative = [(np.full(1000, -0.5), np.full(100, -0.5))] * 3
    positive = negative[:2] + [(np.full(1000, 0.5), np.full(100, 0.5))]
    assert adaptation_certified(negative)[0]
    assert not adaptation_certified(positive)[0]


def test_brier_difference_uses_the_correct_class_label():
    semantic = np.array([0.2])
    adapted = np.array([0.4])
    assert np.isclose(brier_difference(semantic, adapted, 0)[0], 0.12)
    assert np.isclose(brier_difference(semantic, adapted, 1)[0], -0.28)
