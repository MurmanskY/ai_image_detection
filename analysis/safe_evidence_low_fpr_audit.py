"""独立复核 SAFE 低 FPR 原始指标与配对 bootstrap。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_curve

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_seven_low_fpr as low  # noqa: E402
from analysis import safe_evidence_p0 as p0  # noqa: E402
from analysis import safe_evidence_seven as seven  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_low_fpr")


def tpr_levels(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    return np.asarray([tpr[fpr <= level].max() if np.any(fpr <= level) else 0.0
                       for level in low.LEVELS])


def main():
    archived = json.load(open(os.path.join(OUT, "safe_evidence_low_fpr.json")))
    max_tpr_error = max_delta_error = 0.0
    archive_count = interval_count = 0
    for group, seeds in (("codec", p0.SEEDS), ("seven", seven.SEEDS)):
        raw = {method: {str(level): [] for level in low.LEVELS} for method in ("safe", "dou", "qs")}
        for seed in seeds:
            if group == "codec":
                saved = {label: np.load(os.path.join(p0.OUT, f"scores_{label}_seed{seed}.npz"))
                         for label in p0.LABELS}
            else:
                saved = {target: np.load(os.path.join(seven.OUT, f"scores_{target}_seed{seed}.npz"))
                         for target in seven.TARGETS}
            for data in saved.values():
                for method in raw:
                    values = tpr_levels(data["y"], data[method])
                    for level, value in zip(low.LEVELS, values):
                        raw[method][str(level)].append(float(value))
                archive_count += 1
            for baseline in ("dou", "qs"):
                per_gen = {case: (data["y"], data["safe"], data[baseline]) for case, data in saved.items()}
                delta, interval = paired_boot_macro_fast(per_gen, n_boot=2000, seed=291000 + seed)
                expected = archived[group]["comparisons"]["seeds"][baseline][str(seed)]
                assert np.isclose(delta, expected["AUROC"]["mean"])
                assert np.allclose(interval, expected["AUROC"]["CI95"])
                max_delta_error = max(max_delta_error, abs(delta - expected["AUROC"]["mean"]))
                tpr = low.paired_tpr_bootstrap(per_gen, n_boot=1000, seed=292000 + seed)
                for level in low.LEVELS:
                    assert np.isclose(tpr[str(level)]["mean"], expected["TPR"][str(level)]["mean"])
                    assert np.allclose(tpr[str(level)]["CI95"], expected["TPR"][str(level)]["CI95"])
                    interval_count += 1
                interval_count += 1
        for method in raw:
            for level, values in raw[method].items():
                mean = float(np.mean(values))
                expected = archived[group]["raw"][method][f"TPR@{float(level) * 100:g}%FPR"]
                assert np.isclose(mean, expected)
                max_tpr_error = max(max_tpr_error, abs(mean - expected))
    report = {"score_archives": archive_count, "paired_intervals_recomputed": interval_count,
              "max_TPR_error": max_tpr_error, "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "safe_evidence_low_fpr_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
