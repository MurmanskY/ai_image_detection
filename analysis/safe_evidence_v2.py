"""SAFE P2：ImageNetV2 独立真实来源复证。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_official as dou  # noqa: E402
from analysis import qs_external_real_v2 as v2  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.safe_evidence import conformal_evalues, merge_evalues, upper_tail_pvalues  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_v2")
SEEDS = v2.protocol.SEEDS


def evaluate():
    results = {"config": {
        "seeds": SEEDS, "protocol": "ImageNetV2 real and strict-unknown LlamaGen fake; fixed equal SAFE weights",
        "GO": "V2-calibrated mean SAFE-DoU>=-0.005 and >=4/5 paired CI lower>-0.005; original calibration descriptive under shift",
    }, "seeds": {}}
    for seed in SEEDS:
        seed_result = {}
        for calibration in ("original", "v2"):
            dou_data = np.load(os.path.join(dou.OUT, "v2", f"evaluation_{calibration}_seed{seed}.npz"))
            qs_data = np.load(v2.score_path("quantile", calibration, seed))
            assert np.array_equal(dou_data["y"], qs_data["y"])
            assert np.array_equal(dou_data["external_cal_idx"], qs_data["external_cal_idx"])
            assert np.array_equal(dou_data["external_test_idx"], qs_data["external_test_idx"])
            pvalues = [upper_tail_pvalues(data["cal"], data["test"]) for data in (dou_data, qs_data)]
            evalues = [conformal_evalues(values) for values in pvalues]
            safe = merge_evalues(evalues, [0.5, 0.5])
            y = dou_data["y"]
            entry = {method: {"AUROC": float(roc_auc_score(y, values))}
                     for method, values in (("SAFE", safe), ("DoU", dou_data["test"]), ("QS", qs_data["test"]))}
            for name, baseline in (("SAFE_minus_DoU", dou_data["test"]), ("SAFE_minus_QS", qs_data["test"])):
                delta, interval = paired_boot_macro_fast(
                    {"V2": (y, safe, baseline)}, n_boot=2000,
                    seed=(271200 if calibration == "original" else 272200) + seed)
                entry[name] = {"delta": delta, "CI95": interval}
            seed_result[calibration] = entry
            np.savez(os.path.join(OUT, f"scores_{calibration}_seed{seed}.npz"),
                     y=y, safe=safe, dou=dou_data["test"], qs=qs_data["test"],
                     p_dou=pvalues[0], p_qs=pvalues[1], e_dou=evalues[0], e_qs=evalues[1])
        results["seeds"][str(seed)] = seed_result
        print(f"seed={seed} V2 SAFE={seed_result['v2']['SAFE']['AUROC']:.6f} DoU={seed_result['v2']['DoU']['AUROC']:.6f}", flush=True)
    summary = {}
    for calibration in ("original", "v2"):
        summary[calibration] = {}
        for method in ("SAFE", "DoU", "QS"):
            values = [results["seeds"][str(seed)][calibration][method]["AUROC"] for seed in SEEDS]
            summary[calibration][method] = float(np.mean(values))
    noninferior = sum(results["seeds"][str(seed)]["v2"]["SAFE_minus_DoU"]["CI95"][0] > -0.005
                      for seed in SEEDS)
    decision = {"V2_mean_SAFE_minus_DoU": summary["v2"]["SAFE"] - summary["v2"]["DoU"],
                "V2_mean_SAFE_minus_QS": summary["v2"]["SAFE"] - summary["v2"]["QS"],
                "V2_CI_noninferior_seeds": noninferior}
    decision["GO"] = bool(decision["V2_mean_SAFE_minus_DoU"] >= -0.005 and noninferior >= 4)
    results["summary"], results["decision"] = summary, decision
    with open(os.path.join(OUT, "safe_evidence_v2.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"summary": summary, "decision": decision}, indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    evaluate()


if __name__ == "__main__":
    main()
