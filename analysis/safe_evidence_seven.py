"""SAFE P1：七未知家族的固定等权 e-value 非劣验证。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_official as dou  # noqa: E402
from analysis import qs_arf_seven_family as seven  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.safe_evidence import conformal_evalues, merge_evalues, upper_tail_pvalues  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_seven")
SEEDS = seven.SEEDS
TARGETS = seven.TARGETS


def evaluate():
    results = {"config": {
        "seeds": SEEDS, "targets": TARGETS, "protocol": "strict target exclusion; identical 200 real calibration/300 real test/100 fake test; fixed equal SAFE weights",
        "GO": "mean SAFE-DoU>=-0.005; >=4/5 paired CI lower>-0.005; >=5/7 families mean SAFE>=DoU-0.005",
    }, "seeds": {}}
    for seed in SEEDS:
        entries, per_target = {}, {}
        for target in TARGETS:
            dou_data = np.load(os.path.join(dou.OUT, "seven", f"evaluation_{target}_seed{seed}.npz"))
            qs_data = np.load(seven.score_path(target, "fusion_quantile_gate", seed))
            assert np.array_equal(dou_data["y"], qs_data["y"])
            assert np.array_equal(dou_data["external_cal_idx"], qs_data["external_cal_idx"])
            assert np.array_equal(dou_data["external_test_idx"], qs_data["external_test_idx"])
            pvalues = [upper_tail_pvalues(data["cal"], data["test"]) for data in (dou_data, qs_data)]
            evalues = [conformal_evalues(values) for values in pvalues]
            safe = merge_evalues(evalues, [0.5, 0.5])
            y = dou_data["y"]
            per_target[target] = {method: float(roc_auc_score(y, values))
                                  for method, values in (("SAFE", safe), ("DoU", dou_data["test"]),
                                                         ("QS", qs_data["test"]))}
            entries[target] = (y, safe, dou_data["test"], qs_data["test"])
            np.savez(os.path.join(OUT, f"scores_{target}_seed{seed}.npz"),
                     y=y, safe=safe, dou=dou_data["test"], qs=qs_data["test"],
                     p_dou=pvalues[0], p_qs=pvalues[1], e_dou=evalues[0], e_qs=evalues[1])
        seed_result = {"per_target": per_target}
        for index, method in ((1, "SAFE"), (2, "DoU"), (3, "QS")):
            seed_result[method] = float(np.mean([roc_auc_score(entry[0], entry[index])
                                                 for entry in entries.values()]))
        for name, baseline_index, bootstrap_seed in (
                ("SAFE_minus_DoU", 2, 261200 + seed), ("SAFE_minus_QS", 3, 262200 + seed)):
            delta, interval = paired_boot_macro_fast(
                {target: (entry[0], entry[1], entry[baseline_index]) for target, entry in entries.items()},
                n_boot=2000, seed=bootstrap_seed)
            seed_result[name] = {"delta": delta, "CI95": interval}
        results["seeds"][str(seed)] = seed_result
        print(f"seed={seed} SAFE={seed_result['SAFE']:.6f} DoU={seed_result['DoU']:.6f} QS={seed_result['QS']:.6f}", flush=True)
    summary = {}
    for method in ("SAFE", "DoU", "QS"):
        macro = [results["seeds"][str(seed)][method] for seed in SEEDS]
        per_target = {target: float(np.mean([results["seeds"][str(seed)]["per_target"][target][method]
                                             for seed in SEEDS])) for target in TARGETS}
        summary[method] = {"macro_mean": float(np.mean(macro)), "per_target": per_target,
                           "worst_target": min(per_target.values())}
    noninferior_ci = sum(results["seeds"][str(seed)]["SAFE_minus_DoU"]["CI95"][0] > -0.005
                         for seed in SEEDS)
    noninferior_targets = sum(summary["SAFE"]["per_target"][target]
                              >= summary["DoU"]["per_target"][target] - 0.005 for target in TARGETS)
    decision = {"mean_SAFE_minus_DoU": summary["SAFE"]["macro_mean"] - summary["DoU"]["macro_mean"],
                "mean_SAFE_minus_QS": summary["SAFE"]["macro_mean"] - summary["QS"]["macro_mean"],
                "CI_noninferior_seeds": noninferior_ci, "noninferior_targets": noninferior_targets}
    decision["GO"] = bool(decision["mean_SAFE_minus_DoU"] >= -0.005
                          and noninferior_ci >= 4 and noninferior_targets >= 5)
    results["summary"], results["decision"] = summary, decision
    with open(os.path.join(OUT, "safe_evidence_seven.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"summary": summary, "decision": decision}, indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    evaluate()


if __name__ == "__main__":
    main()
