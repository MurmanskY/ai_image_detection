"""独立复核 SAFE-α 大 V2 的数据隔离、p/e-value、AUROC 和阈值。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_external_real_p0 as external_real  # noqa: E402
from analysis.safe_alpha import optimal_exponent  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_alpha_v2_large")
ROOT = os.path.join(PROJ, "data", "imagenetv2", "safe_alpha2000")
SEEDS = (0, 1, 2, 3, 4)


def main():
    archived = json.load(open(os.path.join(OUT, "safe_alpha_v2_large.json")))
    manifest = json.load(open(os.path.join(ROOT, "manifest.json")))
    assert len(manifest) == 2000
    prefixes = {row["prefix"] for row in manifest}
    assert len(prefixes) == 2000 and not prefixes & set(external_real.selected_members(n=300))
    assert len({row["path"] for row in manifest}) == 2000
    max_p_error = max_score_error = max_auroc_error = max_rate_error = 0.0
    archive_count = threshold_count = 0
    for seed in SEEDS:
        data = np.load(os.path.join(OUT, f"scores_seed{seed}.npz"))
        cal_idx, test_idx = data["external_cal_idx"], data["external_test_idx"]
        assert len(cal_idx) == len(test_idx) == 1000
        assert not np.intersect1d(cal_idx, test_idx).size
        assert np.array_equal(np.sort(np.concatenate([cal_idx, test_idx])), np.arange(2000))
        y = data["y"]
        assert np.array_equal(y, np.array([0] * 1000 + [1] * 1000))
        pvalues = []
        for cal_key, score_key, saved_key in (("dou_cal", "dou", "p_dou"), ("qs_cal", "qs", "p_qs")):
            cal, scores = data[cal_key], data[score_key]
            p = (1 + (cal[None, :] >= scores[:, None]).sum(axis=1)) / (len(cal) + 1)
            assert np.allclose(data[saved_key], p)
            max_p_error = max(max_p_error, float(np.max(np.abs(data[saved_key] - p))))
            pvalues.append(p)
        for method in ("SAFE", "SAFE-alpha"):
            for alpha in (0.05, 0.1, 0.2):
                exponent = 0.5 if method == "SAFE" else optimal_exponent(alpha, 1000)["exponent"]
                score = 0.5 * ((1 - exponent) * pvalues[0]**(-exponent)
                               + (1 - exponent) * pvalues[1]**(-exponent))
                saved_score = data[f"{method}_{alpha}"]
                assert np.allclose(saved_score, score)
                max_score_error = max(max_score_error, float(np.max(np.abs(saved_score - score))))
                expected = archived["seeds"][str(seed)]["methods"][method][str(alpha)]
                fpr = float((score[:1000] >= 1 / alpha).mean())
                tpr = float((score[1000:] >= 1 / alpha).mean())
                assert np.isclose(fpr, expected["FPR"]) and np.isclose(tpr, expected["TPR"])
                max_rate_error = max(max_rate_error, abs(fpr - expected["FPR"]), abs(tpr - expected["TPR"]))
                threshold_count += 1
                if (method == "SAFE-alpha" and alpha == 0.05) or (method == "SAFE" and alpha == 0.05):
                    auroc = float(roc_auc_score(y, score))
                    expected_auc = archived["seeds"][str(seed)]["methods"][method]["AUROC"]
                    assert np.isclose(auroc, expected_auc)
                    max_auroc_error = max(max_auroc_error, abs(auroc - expected_auc))
        for method in ("DoU", "QS"):
            auroc = float(roc_auc_score(y, data[method.lower()]))
            expected = archived["seeds"][str(seed)]["AUROC"][method]
            assert np.isclose(auroc, expected)
            max_auroc_error = max(max_auroc_error, abs(auroc - expected))
        archive_count += 1
    for method in ("SAFE", "SAFE-alpha"):
        assert np.isclose(np.mean([archived["seeds"][str(seed)]["methods"][method]["AUROC"]
                                   for seed in SEEDS]), archived["summary"][method]["AUROC"])
        for alpha in (0.05, 0.1, 0.2):
            rows = [archived["seeds"][str(seed)]["methods"][method][str(alpha)] for seed in SEEDS]
            expected = archived["summary"][method][str(alpha)]
            assert np.isclose(np.mean([row["FPR"] for row in rows]), expected["FPR_mean"])
            assert np.isclose(np.mean([row["TPR"] for row in rows]), expected["TPR_mean"])
            assert max(row["FPR"] for row in rows) == expected["FPR_max"]
    decision = archived["decision"]
    assert decision["GO"] == bool(all(value for key, value in decision.items() if key != "GO"))
    report = {"unused_V2_images": len(manifest), "old_subset_overlap": 0,
              "score_archives": archive_count, "thresholds_recomputed": threshold_count,
              "max_pvalue_error": max_p_error, "max_score_error": max_score_error,
              "max_AUROC_error": max_auroc_error, "max_rate_error": max_rate_error, "passed": True}
    with open(os.path.join(OUT, "safe_alpha_v2_large_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
