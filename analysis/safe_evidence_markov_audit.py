"""独立复核 SAFE Markov 分数、阈值 FPR/TPR 与 AUROC。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_official as dou  # noqa: E402
from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_markov")
SEEDS = sensitivity.protocol.SEEDS
ALPHAS = (0.05, 0.1, 0.2)


def main():
    archived = json.load(open(os.path.join(OUT, "safe_evidence_markov.json")))
    max_score_error = max_auroc_error = max_rate_error = 0.0
    archive_count = threshold_count = 0
    for seed in SEEDS:
        dou_data = np.load(os.path.join(dou.OUT, "main", f"evaluation_seed{seed}.npz"))
        qs_data = np.load(sensitivity.score_path("alpha_0.05", seed))
        pvalues = [(1 + (data["cal"][None, :] >= data["test"][:, None]).sum(axis=1))
                   / (len(data["cal"]) + 1) for data in (dou_data, qs_data)]
        safe = 0.5 * (0.5 * pvalues[0]**-0.5 + 0.5 * pvalues[1]**-0.5)
        saved = np.load(os.path.join(OUT, f"scores_seed{seed}.npz"))
        assert np.allclose(saved["safe"], safe)
        max_score_error = max(max_score_error, float(np.max(np.abs(saved["safe"] - safe))))
        y = dou_data["y"]
        n_real = int((y == 0).sum())
        auroc = float(roc_auc_score(y, safe))
        assert np.isclose(auroc, archived["seeds"][str(seed)]["AUROC"])
        max_auroc_error = max(max_auroc_error, abs(auroc - archived["seeds"][str(seed)]["AUROC"]))
        for alpha in ALPHAS:
            threshold = 1 / alpha
            fpr = float((safe[:n_real] >= threshold).mean())
            tpr = float((safe[n_real:] >= threshold).mean())
            expected = archived["seeds"][str(seed)]["thresholds"][str(alpha)]
            assert np.isclose(fpr, expected["FPR"]) and np.isclose(tpr, expected["TPR"])
            assert (fpr <= alpha) == expected["nominal_FPR_satisfied"]
            max_rate_error = max(max_rate_error, abs(fpr - expected["FPR"]), abs(tpr - expected["TPR"]))
            threshold_count += 1
        for method, data in (("DoU", dou_data), ("QS", qs_data)):
            tau = conformal_tau(data["cal"])
            fpr = float((data["test"][:n_real] > tau).mean())
            tpr = float((data["test"][n_real:] > tau).mean())
            expected = archived["seeds"][str(seed)][method]
            assert np.isclose(fpr, expected["FPR"]) and np.isclose(tpr, expected["TPR"])
        archive_count += 1
    for alpha in ALPHAS:
        rows = [archived["seeds"][str(seed)]["thresholds"][str(alpha)] for seed in SEEDS]
        summary = archived["summary"]["thresholds"][str(alpha)]
        assert np.isclose(np.mean([row["FPR"] for row in rows]), summary["FPR_mean"])
        assert np.isclose(np.mean([row["TPR"] for row in rows]), summary["TPR_mean"])
        assert max(row["FPR"] for row in rows) == summary["FPR_max"]
    report = {"score_archives": archive_count, "thresholds_recomputed": threshold_count,
              "max_score_error": max_score_error, "max_AUROC_error": max_auroc_error,
              "max_rate_error": max_rate_error, "passed": True}
    with open(os.path.join(OUT, "safe_evidence_markov_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
