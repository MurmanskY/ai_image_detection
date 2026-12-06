"""独立复核 SAFE-α V2 专家分解诊断。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis.safe_alpha import optimal_exponent  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_alpha_v2_large")
SEEDS = (0, 1, 2, 3, 4)


def main():
    archived = json.load(open(os.path.join(OUT, "safe_alpha_v2_diagnostics.json")))
    max_auroc_error = max_rate_error = max_fraction_error = 0.0
    threshold_count = 0
    for seed in SEEDS:
        data = np.load(os.path.join(OUT, f"scores_seed{seed}.npz"))
        y = data["y"]
        for alpha in (0.05, 0.1, 0.2):
            exponent = optimal_exponent(alpha, 1000)["exponent"]
            e_dou = (1 - exponent) * data["p_dou"]**(-exponent)
            e_qs = (1 - exponent) * data["p_qs"]**(-exponent)
            for method, score in (("DoU-only", e_dou), ("QS-only", e_qs),
                                  ("SAFE-alpha", 0.5 * (e_dou + e_qs))):
                expected = archived["seeds"][str(seed)][method][str(alpha)]
                auroc = float(roc_auc_score(y, score))
                fpr = float((score[:1000] >= 1 / alpha).mean())
                tpr = float((score[1000:] >= 1 / alpha).mean())
                assert np.isclose(auroc, expected["AUROC"])
                assert np.isclose(fpr, expected["FPR"]) and np.isclose(tpr, expected["TPR"])
                max_auroc_error = max(max_auroc_error, abs(auroc - expected["AUROC"]))
                max_rate_error = max(max_rate_error, abs(fpr - expected["FPR"]), abs(tpr - expected["TPR"]))
                threshold_count += 1
        for expert in ("dou", "qs"):
            fraction = float((data[f"p_{expert}"][1000:] == 1 / 1001).mean())
            expected = archived["seeds"][str(seed)][f"{expert}_p_quantiles"]["fake_minimum_p_fraction"]
            assert np.isclose(fraction, expected)
            max_fraction_error = max(max_fraction_error, abs(fraction - expected))
    for method in ("DoU-only", "QS-only", "SAFE-alpha"):
        for alpha in (0.05, 0.1, 0.2):
            rows = [archived["seeds"][str(seed)][method][str(alpha)] for seed in SEEDS]
            expected = archived["summary"][method][str(alpha)]
            assert np.isclose(np.mean([row["AUROC"] for row in rows]), expected["AUROC"])
            assert np.isclose(np.mean([row["FPR"] for row in rows]), expected["FPR_mean"])
            assert np.isclose(np.mean([row["TPR"] for row in rows]), expected["TPR_mean"])
    report = {"thresholds_recomputed": threshold_count, "max_AUROC_error": max_auroc_error,
              "max_rate_error": max_rate_error, "max_minimum_p_fraction_error": max_fraction_error,
              "passed": True}
    with open(os.path.join(OUT, "safe_alpha_v2_diagnostics_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
