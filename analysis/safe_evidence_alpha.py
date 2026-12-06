"""SAFE-α：只由名义风险和 calibration 大小确定 e-value 指数。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_official as dou  # noqa: E402
from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis import safe_evidence_markov as markov  # noqa: E402
from analysis import safe_evidence_p0 as p0  # noqa: E402
from analysis import safe_evidence_seven as seven  # noqa: E402
from analysis.safe_alpha import optimal_exponent  # noqa: E402
from analysis.safe_evidence import conformal_evalues, merge_evalues  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_alpha")


def threshold_metrics(y, score, alpha):
    n_real = int((y == 0).sum())
    threshold = 1 / alpha
    return {"FPR": float((score[:n_real] >= threshold).mean()),
            "TPR": float((score[n_real:] >= threshold).mean())}


def evaluate_main():
    results = {"seeds": {}}
    for seed in markov.SEEDS:
        saved = np.load(os.path.join(markov.OUT, f"scores_seed{seed}.npz"))
        y = saved["y"]
        seed_result = {}
        for alpha in markov.ALPHAS:
            learned = optimal_exponent(alpha, 3000)
            evalues = [conformal_evalues(saved[key], learned["exponent"]) for key in ("p_dou", "p_qs")]
            score = merge_evalues(evalues, [0.5, 0.5])
            entry = {**learned, "AUROC": float(roc_auc_score(y, score)), **threshold_metrics(y, score, alpha)}
            seed_result[str(alpha)] = entry
            np.savez(os.path.join(OUT, f"main_seed{seed}_alpha{alpha}.npz"),
                     y=y, safe_alpha=score, e_dou=evalues[0], e_qs=evalues[1])
        results["seeds"][str(seed)] = seed_result
    summary = {}
    for alpha in markov.ALPHAS:
        rows = [results["seeds"][str(seed)][str(alpha)] for seed in markov.SEEDS]
        summary[str(alpha)] = {"exponent": rows[0]["exponent"], "p_cutoff": rows[0]["p_cutoff"],
                               "AUROC": float(np.mean([row["AUROC"] for row in rows])),
                               "FPR_mean": float(np.mean([row["FPR"] for row in rows])),
                               "FPR_max": max(row["FPR"] for row in rows),
                               "TPR_mean": float(np.mean([row["TPR"] for row in rows]))}
    results["summary"] = summary
    return results


def evaluate_group(group):
    seeds = p0.SEEDS if group == "codec" else seven.SEEDS
    cases = p0.LABELS if group == "codec" else seven.TARGETS
    root = p0.OUT if group == "codec" else seven.OUT
    calibration_size = 500 if group == "codec" else 200
    learned = optimal_exponent(0.05, calibration_size)
    macro, fprs, tprs, per_case = [], [], [], {case: [] for case in cases}
    for seed in seeds:
        entries = []
        for case in cases:
            saved = np.load(os.path.join(root, f"scores_{case}_seed{seed}.npz"))
            evalues = [conformal_evalues(saved[key], learned["exponent"]) for key in ("p_dou", "p_qs")]
            score = merge_evalues(evalues, [0.5, 0.5])
            y = saved["y"]
            entries.append(float(roc_auc_score(y, score)))
            per_case[case].append(entries[-1])
            rates = threshold_metrics(y, score, 0.05)
            fprs.append(rates["FPR"])
            tprs.append(rates["TPR"])
            np.savez(os.path.join(OUT, f"{group}_{case}_seed{seed}.npz"),
                     y=y, safe_alpha=score, e_dou=evalues[0], e_qs=evalues[1])
        macro.append(float(np.mean(entries)))
    return {"config": learned, "macro_AUROC": float(np.mean(macro)),
            "per_case_AUROC": {case: float(np.mean(values)) for case, values in per_case.items()},
            "alpha_0.05": {"FPR_mean": float(np.mean(fprs)), "FPR_max": max(fprs),
                           "TPR_mean": float(np.mean(tprs))}}


def main():
    os.makedirs(OUT, exist_ok=True)
    main_results = evaluate_main()
    codec = evaluate_group("codec")
    seven_results = evaluate_group("seven")
    equal = json.load(open(os.path.join(p0.OUT, "safe_evidence_p0.json")))
    seven_equal = json.load(open(os.path.join(seven.OUT, "safe_evidence_seven.json")))
    decision = {
        "main_alpha_0.05_TPR>=0.90": bool(main_results["summary"]["0.05"]["TPR_mean"] >= 0.90),
        "main_alpha_0.05_FPR<=0.05_all": bool(main_results["summary"]["0.05"]["FPR_max"] <= 0.05),
        "codec_AUROC_noninferior": bool(codec["macro_AUROC"] >= equal["summary"]["SAFE"]["macro_mean"] - 0.005),
        "seven_AUROC_noninferior": bool(seven_results["macro_AUROC"] >= seven_equal["summary"]["SAFE"]["macro_mean"] - 0.005),
    }
    decision["GO"] = bool(all(decision.values()))
    results = {"config": {"protocol": "post-fixed-b0.5 theory-driven exponent; no scores or labels used to choose b; equal expert weights retained",
                          "GO": "main alpha0.05 TPR>=0.90 and all FPR<=0.05; codec/seven AUROC>=equal SAFE-0.005"},
               "main": main_results, "codec": codec, "seven": seven_results, "decision": decision}
    with open(os.path.join(OUT, "safe_evidence_alpha.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
