import numpy as np

from analysis.cycle_residual_mean_variance import MeanVarianceResidualizer
from analysis.cycle_residual_stats import ConditionalResidualizer


def images(seed=0):
    rng = np.random.RandomState(seed)
    output = []
    for _ in range(12):
        image = rng.normal(size=(3, 20))
        image[:, 17] = np.arange(3) / 2
        output.append(image)
    return output


def test_global_ridge_replicates_p0_residual():
    reference, selection = images(2), images(4)
    baseline = ConditionalResidualizer("lqc").fit(reference, selection)
    candidate = MeanVarianceResidualizer("ridge", "global_mad").fit(reference, selection)
    assert np.allclose(candidate.coef, baseline.coef)
    assert np.isclose(candidate.global_scale, baseline.residual_scale)
    for image in selection:
        assert np.isclose(candidate.image_score(image), baseline.components(image, "cycle_residual"))


def test_conditional_mad_uses_independent_selection_scales():
    reference, selection = images(3), images(7)
    model = MeanVarianceResidualizer("ridge", "conditional_mad").fit(reference, selection)
    scales = model.scale(selection)
    _, _, ids = model.design(selection)
    for scale_id in np.unique(ids):
        assert np.allclose(scales[ids == scale_id], model.scale_by_id[float(scale_id)])
    assert model.selection_scale_summary["max_ratio_to_global_MAD"] > 0


def test_variance_and_quantile_scores_are_finite_and_positive_scale():
    for scale_model in ("conditional_variance", "conditional_quantile"):
        model = MeanVarianceResidualizer("ridge", scale_model).fit(images(8), images(9))
        scales = model.scale(images(10))
        assert np.isfinite(scales).all() and (scales > 0).all()
        assert np.isfinite(model.residual(images(10))).all()
        assert model.scale_estimator is not None


def test_nonlinear_mean_variance_is_finite_on_unseen_images():
    model = MeanVarianceResidualizer("nonlinear", "conditional_variance", seed=4).fit(
        images(11), images(12))
    scores = [model.image_score(image) for image in images(13)]
    assert np.isfinite(scores).all()
    assert model.mean_estimator is not None and model.scale_estimator is not None
