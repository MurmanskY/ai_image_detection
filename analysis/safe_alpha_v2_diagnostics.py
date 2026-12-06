"""SAFE-α V2 外部 TPR 失效的专家分解诊断，不选择权重或指数。"""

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
    results = {"config": {"protocol": "same frozen V2 scores; DoU-only/QS-only/SAFE-alpha; diagnostic only, no selection"},
               "seeds": {}}
    for seed in SEEDS:
        data = np.load(os.path.join(OUT, f"scores_seed{seed}.npz"))
        y = data["y"]
        seed_result = {}
        for alpha in (0.05, 0.1, 0.2):
            exponent = optimal_exponent(alpha, 1000)["exponent"]
            e_dou = (1 - exponent) * data["p_dou"]**(-exponent)
            e_qs = (1 - exponent) * data["p_qs"]**(-exponent)
            methods = {"DoU-only": e_dou, "QS-only": e_qs, "SAFE-alpha": 0.5 * (e_dou + e_qs)}
            for method, score in methods.items():
                seed_result.setdefault(method, {})[str(alpha)] = {
                    "AUROC": float(roc_auc_score(y, score)),
                    "FPR": float((score[:1000] >= 1 / alpha).mean()),
                    "TPR": float((score[1000:] >= 1 / alpha).mean()),
                }
        for expert in ("dou", "qs"):
            p = data[f"p_{expert}"]
            seed_result[f"{expert}_p_quantiles"] = {
                "real": np.quantile(p[:1000], [0.01, 0.05, 0.5]).tolist(),
                "fake": np.quantile(p[1000:], [0.01, 0.05, 0.1, 0.5]).tolist(),
                "fake_minimum_p_fraction": float((p[1000:] == 1 / 1001).mean()),
            }
        results["seeds"][str(seed)] = seed_result
    summary = {}
    for method in ("DoU-only", "QS-only", "SAFE-alpha"):
        summary[method] = {}
        for alpha in (0.05, 0.1, 0.2):
            rows = [results["seeds"][str(seed)][method][str(alpha)] for seed in SEEDS]
            summary[method][str(alpha)] = {
                "AUROC": float(np.mean([row["AUROC"] for row in rows])),
                "FPR_mean": float(np.mean([row["FPR"] for row in rows])),
                "FPR_max": max(row["FPR"] for row in rows),
                "TPR_mean": float(np.mean([row["TPR"] for row in rows])),
            }
    results["summary"] = summary
    with open(os.path.join(OUT, "safe_alpha_v2_diagnostics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    for expert in ("dou", "qs"):
        print(expert, "mean fake minimum-p fraction", np.mean([
            results["seeds"][str(seed)][f"{expert}_p_quantiles"]["fake_minimum_p_fraction"] for seed in SEEDS]))


if __name__ == "__main__":
    main()
