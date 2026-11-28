"""真实参考条件残差的可消融统计模型。"""

import numpy as np

CONDITION_COLUMNS = {
    "raw_r": (),
    "l": tuple(range(16)),
    "q": (18,),
    "lq": tuple(range(16)) + (18,),
    "lqc": tuple(range(16)) + (16, 17, 18),
}


def flatten_images(images, columns):
    rows, targets, scale_ids = [], [], []
    for image in images:
        image = np.asarray(image, dtype=np.float64)
        rows.append(image[:, columns])
        targets.append(image[:, 19])
        scale_ids.append(image[:, 17])
    if not rows:
        raise ValueError("at least one image is required")
    x = np.concatenate(rows) if columns else np.empty((sum(map(len, targets)), 0))
    return x, np.concatenate(targets), np.concatenate(scale_ids)


def shuffle_within_scale(x, scale_ids, seed):
    shuffled = np.array(x, copy=True)
    rng = np.random.RandomState(seed)
    for scale_id in np.unique(scale_ids):
        indices = np.flatnonzero(scale_ids == scale_id)
        shuffled[indices] = x[rng.permutation(indices)]
    return shuffled


def robust_scale(residual):
    center = np.median(residual)
    return float(1.4826 * np.median(np.abs(residual - center)) + 1e-6)


class ConditionalResidualizer:
    def __init__(self, condition="lqc", ridge=1.0, shuffle=False, shuffle_seed=0):
        if condition not in CONDITION_COLUMNS:
            raise ValueError(f"unknown condition: {condition}")
        self.condition = condition
        self.columns = CONDITION_COLUMNS[condition]
        self.ridge = float(ridge)
        self.shuffle = bool(shuffle)
        self.shuffle_seed = int(shuffle_seed)
        self.coef = None
        self.residual_scale = None
        self.selection_r2 = None

    def design(self, images):
        x, y, scale_ids = flatten_images(images, self.columns)
        return np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1), y, scale_ids

    def fit(self, real_reference, real_selection):
        x, y, scale_ids = self.design(real_reference)
        if self.condition == "raw_r":
            self.coef = np.zeros(x.shape[1], dtype=np.float64)
        else:
            if self.shuffle:
                if self.condition != "lqc":
                    raise ValueError("the preregistered shuffle control requires LQc")
                joint_lq = np.concatenate([x[:, :16], x[:, 18:19]], axis=1)
                joint_lq = shuffle_within_scale(joint_lq, scale_ids, self.shuffle_seed)
                x[:, :16] = joint_lq[:, :16]
                x[:, 18:19] = joint_lq[:, 16:]
            penalty = np.eye(x.shape[1], dtype=np.float64) * self.ridge
            penalty[-1, -1] = 0.0
            self.coef = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        _, selection_y, _ = self.design(real_selection)
        residual = selection_y - self.predict(real_selection)
        self.residual_scale = robust_scale(residual)
        selection_ss = np.sum((selection_y - selection_y.mean()) ** 2)
        self.selection_r2 = float(1.0 - np.sum(residual ** 2) / (selection_ss + 1e-12))
        return self

    def predict(self, images):
        if self.coef is None:
            raise ValueError("residualizer is not fitted")
        x, _, _ = self.design(images)
        return x @ self.coef

    def components(self, image, component):
        if self.residual_scale is None:
            raise ValueError("residualizer is not fitted")
        x, reconstruction, _ = self.design([image])
        predicted = x @ self.coef
        if component == "reconstruction":
            value = reconstruction
        elif component == "conditional_prediction":
            value = predicted
        elif component == "cycle_residual":
            value = reconstruction - predicted
        else:
            raise ValueError(f"unknown component: {component}")
        return float(value.mean() / self.residual_scale)
