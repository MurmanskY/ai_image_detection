"""SAFE 主协议大 calibration 的 Markov e-value 判决验证。"""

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
from analysis.safe_evidence import conformal_evalues, merge_evalues, upper_tail_pvalues  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_markov")
SEEDS = sensitivity.protocol.SEEDS
ALPHAS = (0.05, 0.1, 0.2)


def evaluate():
    results = {"config": {
        "seeds": SEEDS, "alphas": ALPHAS,
        "protocol": "3000 original real calibration/2500 real test/1000 strict-unknown LlamaGen fake; fixed equal SAFE weights; reject fake when e>=1/alpha",
        "note": "Markov FPR guarantee assumes real exchangeability; observed finite-sample FPR is descriptive, not a per-seed deterministic bound",
    }, "seeds": {}}
    for seed in SEEDS:
        dou_data = np.load(os.path.join(dou.OUT, "main", f"evaluation_seed{seed}.npz"))
        qs_data = np.load(sensitivity.score_path("alpha_0.05", seed))
        assert len(dou_data["cal"]) == len(qs_data["cal"]) == 3000
        assert np.array_equal(dou_data["y"], qs_data["y"])
        assert np.array_equal(dou_data["external_cal_idx"], qs_data["external_cal_idx"])
        assert np.array_equal(dou_data["external_test_idx"], qs_data["external_test_idx"])
        pvalues = [upper_tail_pvalues(data["cal"], data["test"]) for data in (dou_data, qs_data)]
        evalues = [conformal_evalues(values) for values in pvalues]
        safe = merge_evalues(evalues, [0.5, 0.5])
        y = dou_data["y"]
        n_real = int((y == 0).sum())
        entry = {"AUROC": float(roc_auc_score(y, safe)), "max_evalue": float(safe.max()),
                 "thresholds": {}}
        for alpha in ALPHAS:
            threshold = 1 / alpha
            fpr = float((safe[:n_real] >= threshold).mean())
            tpr = float((safe[n_real:] >= threshold).mean())
            entry["thresholds"][str(alpha)] = {"threshold": threshold, "FPR": fpr, "TPR": tpr,
                                               "nominal_FPR_satisfied": bool(fpr <= alpha)}
        for method, data in (("DoU", dou_data), ("QS", qs_data)):
            tau = conformal_tau(data["cal"])
            entry[method] = {"tau": float(tau), "FPR": float((data["test"][:n_real] > tau).mean()),
                             "TPR": float((data["test"][n_real:] > tau).mean())}
        results["seeds"][str(seed)] = entry
        np.savez(os.path.join(OUT, f"scores_seed{seed}.npz"), y=y, safe=safe,
                 p_dou=pvalues[0], p_qs=pvalues[1], e_dou=evalues[0], e_qs=evalues[1])
        print(f"seed={seed} {entry}", flush=True)
    summary = {"AUROC": float(np.mean([results["seeds"][str(seed)]["AUROC"] for seed in SEEDS])), "thresholds": {}}
    for alpha in ALPHAS:
        rows = [results["seeds"][str(seed)]["thresholds"][str(alpha)] for seed in SEEDS]
        summary["thresholds"][str(alpha)] = {
            "FPR_mean": float(np.mean([row["FPR"] for row in rows])),
            "FPR_max": max(row["FPR"] for row in rows),
            "TPR_mean": float(np.mean([row["TPR"] for row in rows])),
            "nominal_satisfied_seeds": sum(row["nominal_FPR_satisfied"] for row in rows),
        }
    results["summary"] = summary
    with open(os.path.join(OUT, "safe_evidence_markov.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    evaluate()


if __name__ == "__main__":
    main()
