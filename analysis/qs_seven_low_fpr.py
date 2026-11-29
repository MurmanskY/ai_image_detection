"""七家族相同分数上的 QS/普通融合/语义配对 AUROC 与低 FPR bootstrap。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_curve

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_arf_seven_family as seven  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = seven.OUT
COMPARISONS = {
    "quantile_minus_plain": ("fusion_quantile_gate", "fusion_plain"),
    "quantile_minus_semantic": ("fusion_quantile_gate", "semantic"),
    "plain_minus_semantic": ("fusion_plain", "semantic"),
}
LEVELS = (0.01, 0.05)


def tpr_levels(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    return np.asarray([tpr[fpr <= level].max() if np.any(fpr <= level) else 0.0
                       for level in LEVELS])


def paired_tpr_bootstrap(per_gen, n_boot=1000, seed=0):
    generators = list(per_gen)
    n = len(per_gen[generators[0]][0])
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, n, size=(n_boot, len(generators), n))
    deltas = np.zeros((n_boot, len(LEVELS)), dtype=np.float64)
    for generator_index, generator in enumerate(generators):
        y, candidate, baseline = per_gen[generator]
        idx = indices[:, generator_index]
        sampled_y = y[idx]
        for bootstrap in range(n_boot):
            deltas[bootstrap] += tpr_levels(sampled_y[bootstrap], candidate[idx[bootstrap]]) \
                - tpr_levels(sampled_y[bootstrap], baseline[idx[bootstrap]])
    deltas /= len(generators)
    return {str(level): {"mean": float(np.mean(deltas[:, index])),
                         "CI95": [float(np.percentile(deltas[:, index], 2.5)),
                                  float(np.percentile(deltas[:, index], 97.5))]}
            for index, level in enumerate(LEVELS)}


def compute(comparison, seed, n_boot=1000):
    candidate_method, baseline_method = COMPARISONS[comparison]
    per_gen = {}
    for target in seven.TARGETS:
        candidate = np.load(seven.score_path(target, candidate_method, seed))
        baseline = np.load(seven.score_path(target, baseline_method, seed))
        assert np.array_equal(candidate["y"], baseline["y"])
        per_gen[target] = (candidate["y"], candidate["test"], baseline["test"])
    delta, interval = paired_boot_macro_fast(per_gen, n_boot=2000, seed=151000 + seed)
    return {"AUROC": {"mean": delta, "CI95": interval},
            "TPR": paired_tpr_bootstrap(per_gen, n_boot=n_boot, seed=152000 + seed)}


def main():
    results = {"config": {
        "seeds": seven.SEEDS, "targets": seven.TARGETS, "comparisons": COMPARISONS,
        "protocol": "identical saved images/scores; paired macro bootstrap; TPR ROC recomputed per resample",
        "AUROC_bootstrap": 2000, "TPR_bootstrap": 1000,
        "note": "descriptive paired comparison; no hyperparameter or test selection",
    }, "comparisons": {}}
    for comparison in COMPARISONS:
        rows = {str(seed): compute(comparison, seed) for seed in seven.SEEDS}
        summary = {"AUROC_mean_delta": float(np.mean([row["AUROC"]["mean"] for row in rows.values()])),
                   "AUROC_positive_CI_seeds": sum(row["AUROC"]["CI95"][0] > 0 for row in rows.values()),
                   "AUROC_negative_CI_seeds": sum(row["AUROC"]["CI95"][1] < 0 for row in rows.values())}
        for level in LEVELS:
            entries = [row["TPR"][str(level)] for row in rows.values()]
            summary[f"TPR@{level * 100:g}%FPR"] = {
                "mean_delta": float(np.mean([entry["mean"] for entry in entries])),
                "positive_CI_seeds": sum(entry["CI95"][0] > 0 for entry in entries),
                "negative_CI_seeds": sum(entry["CI95"][1] < 0 for entry in entries),
            }
        results["comparisons"][comparison] = {"seeds": rows, "summary": summary}
    with open(os.path.join(OUT, "qs_seven_low_fpr.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({name: value["summary"] for name, value in results["comparisons"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
