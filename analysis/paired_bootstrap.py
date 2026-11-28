"""逐图 paired macro-AUROC bootstrap 的向量化等价实现。"""

import numpy as np
from scipy.stats import rankdata


def resampled_auc(y, scores):
    positive = y.sum(axis=1)
    negative = y.shape[1] - positive
    valid = (positive > 0) & (negative > 0)
    ranks = rankdata(scores, method="average", axis=1)
    rank_sum = (ranks * y).sum(axis=1)
    auc = np.full(len(y), np.nan, dtype=np.float64)
    denominator = positive[valid] * negative[valid]
    auc[valid] = (rank_sum[valid] - positive[valid] * (positive[valid] + 1) / 2) / denominator
    return auc


def paired_boot_macro_fast(per_gen, n_boot=1000, seed=0):
    generators = list(per_gen)
    lengths = {len(values[0]) for values in per_gen.values()}
    if len(lengths) != 1:
        raise ValueError("all generators must have the same paired sample count")
    n = lengths.pop()
    indices = np.empty((n_boot, len(generators), n), dtype=np.int64)
    rng = np.random.RandomState(seed)
    for bootstrap in range(n_boot):
        for generator_index in range(len(generators)):
            indices[bootstrap, generator_index] = rng.randint(0, n, n)
    auc1 = np.empty((n_boot, len(generators)), dtype=np.float64)
    auc2 = np.empty_like(auc1)
    for generator_index, generator in enumerate(generators):
        y, score1, score2 = per_gen[generator]
        y = np.asarray(y, dtype=np.int64)
        resampled_y = y[indices[:, generator_index]]
        auc1[:, generator_index] = resampled_auc(
            resampled_y, np.asarray(score1)[indices[:, generator_index]])
        auc2[:, generator_index] = resampled_auc(
            resampled_y, np.asarray(score2)[indices[:, generator_index]])
    valid = np.isfinite(auc1) & np.isfinite(auc2)
    counts = valid.sum(axis=1)
    deltas = ((auc1 - auc2) * valid).sum(axis=1) / counts
    return float(np.mean(deltas)), [float(np.percentile(deltas, 2.5)),
                                    float(np.percentile(deltas, 97.5))]
