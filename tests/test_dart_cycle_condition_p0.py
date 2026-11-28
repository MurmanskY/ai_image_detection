import numpy as np

from analysis.cycle_residual_stats import (ConditionalResidualizer, flatten_images,
                                           shuffle_within_scale)
from analysis.dart_interaction import CycleResidualizer


def images(seed=0):
    rng = np.random.RandomState(seed)
    first = rng.normal(size=(3, 20))
    second = rng.normal(size=(2, 20))
    first[:, 17] = [0.0, 0.0, 1.0]
    second[:, 17] = [0.0, 1.0]
    return [first, second]


def test_condition_columns_and_scale_groups():
    image_list = images()
    for condition, width in (("raw_r", 0), ("l", 16), ("q", 1), ("lq", 17), ("lqc", 19)):
        model = ConditionalResidualizer(condition)
        x, y, scale = model.design(image_list)
        assert x.shape == (5, width + 1)
        assert np.array_equal(x[:, -1], np.ones(5))
        assert np.array_equal(scale, [0, 0, 1, 0, 1])
        assert np.array_equal(y, np.concatenate([image[:, 19] for image in image_list]))
    x, _, _ = flatten_images(image_list, (18,))
    assert np.array_equal(x[:, 0], np.concatenate([image[:, 18] for image in image_list]))


def test_shuffle_preserves_joint_lq_rows_and_metadata_within_scale():
    rng = np.random.RandomState(4)
    x = rng.normal(size=(20, 17))
    scale = np.repeat([0.0, 1.0], 10)
    shuffled = shuffle_within_scale(x, scale, 8)
    assert not np.array_equal(x, shuffled)
    for scale_id in (0.0, 1.0):
        original = x[scale == scale_id]
        permuted = shuffled[scale == scale_id]
        assert np.allclose(np.sort(original, axis=0), np.sort(permuted, axis=0))
        for row in original:
            assert any(np.array_equal(row, candidate) for candidate in permuted)


def test_lqc_ridge_exactly_replicates_original_residualizer():
    image_list = images(2)
    reference = images(3) + image_list
    selection = images(5)
    old = CycleResidualizer().fit(reference, selection)
    new = ConditionalResidualizer("lqc").fit(reference, selection)
    assert np.allclose(old.coef, new.coef)
    assert np.isclose(old.residual_scale, new.residual_scale)
    for image in selection:
        old_x, old_y = old.design([image])
        old_residual = (old_y - old_x @ old.coef).mean() / old.residual_scale
        assert np.isclose(new.components(image, "cycle_residual"), old_residual)
        reconstruction = old_y.mean() / old.residual_scale
        prediction = (old_x @ old.coef).mean() / old.residual_scale
        assert np.isclose(new.components(image, "reconstruction"), reconstruction)
        assert np.isclose(new.components(image, "conditional_prediction"), prediction)


def test_raw_r_has_zero_conditional_prediction():
    reference = images(7)
    model = ConditionalResidualizer("raw_r").fit(reference, reference)
    assert np.isclose(model.components(reference[0], "conditional_prediction"), 0.0)
    assert np.isclose(model.components(reference[0], "cycle_residual"),
                      model.components(reference[0], "reconstruction"))
    assert np.isfinite(model.residual_scale) and model.residual_scale > 0


def test_model_shuffle_is_joint_lq_and_leaves_metadata_fixed():
    reference = images(21) + images(22)
    model = ConditionalResidualizer("lqc", shuffle=True, shuffle_seed=19).fit(reference, reference)
    x, y, scale = ConditionalResidualizer("lqc").design(reference)
    joint = shuffle_within_scale(np.concatenate([x[:, :16], x[:, 18:19]], axis=1), scale, 19)
    expected = x.copy()
    expected[:, :16] = joint[:, :16]
    expected[:, 18:19] = joint[:, 16:]
    assert np.array_equal(expected[:, 16:18], x[:, 16:18])
    penalty = np.eye(expected.shape[1])
    penalty[-1, -1] = 0.0
    coef = np.linalg.solve(expected.T @ expected + penalty, expected.T @ y)
    assert np.allclose(model.coef, coef)
