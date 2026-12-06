"""独立复核 SAFE-α 指数、分数、阈值和 GO。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import safe_evidence_markov as markov  # noqa: E402
from analysis import safe_evidence_p0 as p0  # noqa: E402
from analysis import safe_evidence_seven as seven  # noqa: E402
from analysis.safe_alpha import optimal_exponent  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_alpha")


def rates(y, score, alpha):
    n_real = int((y == 0).sum())
    return float((score[:n_real] >= 1 / alpha).mean()), float((score[n_real:] >= 1 / alpha).mean())


def main():
    archived = json.load(open(os.path.join(OUT, "safe_evidence_alpha.json")))
    max_score_error = max_auroc_error = max_rate_error = 0.0
    archive_count = threshold_count = 0
    for seed in markov.SEEDS:
        original = np.load(os.path.join(markov.OUT, f"scores_seed{seed}.npz"))
        y = original["y"]
        for alpha in markov.ALPHAS:
            learned = optimal_exponent(alpha, 3000)
            e_dou = (1 - learned["exponent"]) * original["p_dou"]**(-learned["exponent"])
            e_qs = (1 - learned["exponent"]) * original["p_qs"]**(-learned["exponent"])
            score = 0.5 * (e_dou + e_qs)
            saved = np.load(os.path.join(OUT, f"main_seed{seed}_alpha{alpha}.npz"))
            assert np.allclose(saved["safe_alpha"], score)
            max_score_error = max(max_score_error, float(np.max(np.abs(saved["safe_alpha"] - score))))
            auroc = float(roc_auc_score(y, score))
            expected = archived["main"]["seeds"][str(seed)][str(alpha)]
            assert np.isclose(auroc, expected["AUROC"])
            max_auroc_error = max(max_auroc_error, abs(auroc - expected["AUROC"]))
            fpr, tpr = rates(y, score, alpha)
            assert np.isclose(fpr, expected["FPR"]) and np.isclose(tpr, expected["TPR"])
            max_rate_error = max(max_rate_error, abs(fpr - expected["FPR"]), abs(tpr - expected["TPR"]))
            archive_count += 1
            threshold_count += 1
    for group in ("codec", "seven"):
        seeds = p0.SEEDS if group == "codec" else seven.SEEDS
        cases = p0.LABELS if group == "codec" else seven.TARGETS
        root = p0.OUT if group == "codec" else seven.OUT
        learned = optimal_exponent(0.05, 500 if group == "codec" else 200)
        macro, fprs, tprs = [], [], []
        for seed in seeds:
            entries = []
            for case in cases:
                original = np.load(os.path.join(root, f"scores_{case}_seed{seed}.npz"))
                score = 0.5 * ((1 - learned["exponent"]) * original["p_dou"]**(-learned["exponent"])
                               + (1 - learned["exponent"]) * original["p_qs"]**(-learned["exponent"]))
                saved = np.load(os.path.join(OUT, f"{group}_{case}_seed{seed}.npz"))
                assert np.allclose(saved["safe_alpha"], score)
                max_score_error = max(max_score_error, float(np.max(np.abs(saved["safe_alpha"] - score))))
                y = original["y"]
                entries.append(float(roc_auc_score(y, score)))
                fpr, tpr = rates(y, score, 0.05)
                fprs.append(fpr)
                tprs.append(tpr)
                archive_count += 1
                threshold_count += 1
            macro.append(float(np.mean(entries)))
        expected = archived[group]
        assert np.isclose(np.mean(macro), expected["macro_AUROC"])
        assert np.isclose(np.mean(fprs), expected["alpha_0.05"]["FPR_mean"])
        assert np.isclose(np.mean(tprs), expected["alpha_0.05"]["TPR_mean"])
        max_rate_error = max(max_rate_error, abs(np.mean(fprs) - expected["alpha_0.05"]["FPR_mean"]),
                             abs(np.mean(tprs) - expected["alpha_0.05"]["TPR_mean"]))
    for alpha in markov.ALPHAS:
        rows = [archived["main"]["seeds"][str(seed)][str(alpha)] for seed in markov.SEEDS]
        expected = archived["main"]["summary"][str(alpha)]
        assert np.isclose(np.mean([row["AUROC"] for row in rows]), expected["AUROC"])
        assert np.isclose(np.mean([row["FPR"] for row in rows]), expected["FPR_mean"])
        assert np.isclose(np.mean([row["TPR"] for row in rows]), expected["TPR_mean"])
    decision = archived["decision"]
    go = bool(decision["main_alpha_0.05_TPR>=0.90"] and decision["main_alpha_0.05_FPR<=0.05_all"]
              and decision["codec_AUROC_noninferior"] and decision["seven_AUROC_noninferior"])
    assert go == decision["GO"]
    report = {"score_archives": archive_count, "thresholds_recomputed": threshold_count,
              "max_score_error": max_score_error, "max_AUROC_error": max_auroc_error,
              "max_rate_error": max_rate_error, "passed": True}
    with open(os.path.join(OUT, "safe_evidence_alpha_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
