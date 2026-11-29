"""独立重跑七家族低 FPR 配对 bootstrap 并复核归档。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_seven_low_fpr as low  # noqa: E402


def main():
    results = json.load(open(os.path.join(low.OUT, "qs_seven_low_fpr.json")))
    count, max_error = 0, 0.0
    for comparison in low.COMPARISONS:
        for seed in low.seven.SEEDS:
            recomputed = low.compute(comparison, seed)
            archived = results["comparisons"][comparison]["seeds"][str(seed)]
            assert np.isclose(recomputed["AUROC"]["mean"], archived["AUROC"]["mean"])
            assert np.allclose(recomputed["AUROC"]["CI95"], archived["AUROC"]["CI95"])
            max_error = max(max_error, abs(recomputed["AUROC"]["mean"] - archived["AUROC"]["mean"]))
            for level in low.LEVELS:
                key = str(level)
                assert np.isclose(recomputed["TPR"][key]["mean"], archived["TPR"][key]["mean"])
                assert np.allclose(recomputed["TPR"][key]["CI95"], archived["TPR"][key]["CI95"])
            count += 1
    report = {"paired_seed_comparisons": count, "max_AUROC_delta_error": max_error,
              "AUROC_and_TPR_CIs_recomputed": True, "passed": True}
    with open(os.path.join(low.OUT, "qs_seven_low_fpr_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
