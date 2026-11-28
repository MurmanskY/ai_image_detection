"""P1 的真实参考条件均值—方差模型；不使用 fake 标签拟合。"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor, Ridge

from analysis.cycle_residual_stats import CONDITION_COLUMNS, flatten_images, robust_scale

NORMAL_Q75 = 0.6744897501960817


class MeanVarianceResidualizer:
    def __init__(self, mean_model="ridge", scale_model="global_mad", ridge=1.0, seed=0):
        if mean_model not in ("ridge", "nonlinear"):
            raise ValueError(mean_model)
        if scale_model not in ("global_mad", "conditional_mad", "conditional_variance",
                               "conditional_quantile"):
            raise ValueError(scale_model)
        self.mean_model_name = mean_model
        self.scale_model_name = scale_model
        self.ridge = float(ridge)
        self.seed = int(seed)
        self.columns = CONDITION_COLUMNS["lqc"]
        self.coef = None
        self.mean_estimator = None
        self.scale_estimator = None
        self.global_scale = None
        self.scale_correction = 1.0
        self.scale_by_id = None
        self.selection_r2 = None
        self.selection_scale_summary = None

    def design(self, images):
        x, y, scale_ids = flatten_images(images, self.columns)
        return np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1), y, scale_ids

    def _new_nonlinear(self):
        return HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.05, max_iter=100, max_leaf_nodes=15,
            min_samples_leaf=50, l2_regularization=1.0, random_state=self.seed)

    def fit(self, real_reference, real_selection):
        x, y, _ = self.design(real_reference)
        if self.mean_model_name == "ridge":
            penalty = np.eye(x.shape[1], dtype=np.float64) * self.ridge
            penalty[-1, -1] = 0.0
            self.coef = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        else:
            self.mean_estimator = self._new_nonlinear().fit(x[:, :-1], y)
        select_x, select_y, select_scale_ids = self.design(real_selection)
        select_predicted = self.predict(real_selection)
        residual = select_y - select_predicted
        self.global_scale = robust_scale(residual)
        selection_ss = np.sum((select_y - select_y.mean()) ** 2)
        self.selection_r2 = float(1.0 - np.sum(residual ** 2) / (selection_ss + 1e-12))
        if self.scale_model_name == "global_mad":
            pass
        elif self.scale_model_name == "conditional_mad":
            self.scale_by_id = {}
            for scale_id in np.unique(select_scale_ids):
                values = residual[select_scale_ids == scale_id]
                self.scale_by_id[float(scale_id)] = max(robust_scale(values), 0.05 * self.global_scale)
        elif self.scale_model_name == "conditional_variance":
            if self.mean_model_name == "nonlinear":
                self.scale_estimator = self._new_nonlinear().fit(select_x[:, :-1], residual ** 2)
            else:
                self.scale_estimator = Ridge(alpha=self.ridge).fit(select_x[:, :-1], residual ** 2)
            raw_variance = np.maximum(self.scale_estimator.predict(select_x[:, :-1]), 1e-10)
            self.scale_correction = float(np.mean(residual ** 2) / np.mean(raw_variance))
        else:
            self.scale_estimator = QuantileRegressor(
                quantile=0.5, alpha=1e-4, fit_intercept=True, solver="highs").fit(
                    select_x[:, :-1], np.abs(residual))
        selection_scales = self.scale(real_selection)
        self.selection_scale_summary = {
            "mean_ratio_to_global_MAD": float(np.mean(selection_scales / self.global_scale)),
            "min_ratio_to_global_MAD": float(np.min(selection_scales / self.global_scale)),
            "max_ratio_to_global_MAD": float(np.max(selection_scales / self.global_scale)),
        }
        return self

    def predict(self, images):
        if self.coef is None and self.mean_estimator is None:
            raise ValueError("residualizer is not fitted")
        x, _, _ = self.design(images)
        if self.mean_model_name == "ridge":
            return x @ self.coef
        return self.mean_estimator.predict(x[:, :-1])

    def scale(self, images):
        if self.global_scale is None:
            raise ValueError("residualizer is not fitted")
        x, _, scale_ids = self.design(images)
        if self.scale_model_name == "global_mad":
            return np.full(len(x), self.global_scale, dtype=np.float64)
        if self.scale_model_name == "conditional_mad":
            fallback = self.global_scale
            return np.asarray([self.scale_by_id.get(float(scale_id), fallback) for scale_id in scale_ids])
        if self.scale_model_name == "conditional_variance":
            variance = np.maximum(self.scale_estimator.predict(x[:, :-1]), 1e-10)
            scale = np.sqrt(self.scale_correction * variance)
        else:
            scale = np.maximum(self.scale_estimator.predict(x[:, :-1]), 1e-8) / NORMAL_Q75
        return np.clip(scale, 0.05 * self.global_scale, 20.0 * self.global_scale)

    def residual(self, images):
        _, y, _ = self.design(images)
        return (y - self.predict(images)) / self.scale(images)

    def image_score(self, image):
        return float(self.residual([image]).mean())
