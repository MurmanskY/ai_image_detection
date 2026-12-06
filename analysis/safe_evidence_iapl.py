"""SAFE 与 IAPL/DoU/QS 在完全相同随机子集上的配对比较。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import iapl_same_protocol as iapl  # noqa: E402
from analysis import dou_iapl_paired as paired  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.safe_evidence import conformal_evalues, merge_evalues, upper_tail_pvalues  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_iapl")
SEEDS = iapl.SEEDS
GROUPS = ("main", "three", "seven", "codec_matched", "v2")


def group_of(case):
    if case == "main":
        return "main"
    if case in iapl.three.TARGETS:
        return "three"
    if case in iapl.external.TARGETS:
        return "seven"
    if case.startswith("v2_"):
        return "v2"
    if case == "codec_original_original" or (case.startswith("codec_") and case.endswith("_codec")):
        return "codec_matched"
    return None


def metrics(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    result = {"AUROC": float(roc_auc_score(y, scores))}
    for level in (0.01, 0.05):
        mask = fpr <= level
        result[f"TPR@{int(level * 100)}%FPR"] = float(tpr[mask].max()) if np.any(mask) else 0.0
    return result


def compute(case, seed):
    spec = next(spec for spec in iapl.specs(iapl.GROUPS, seed) if spec[0] == case)
    _, _, cal_idx, test_idx, _, fake_idx, qs_path, n_cal, n_real, n_fake = spec
    positions = iapl.subset_positions(case, seed, (n_cal, n_real, n_fake),
                                      (len(cal_idx), len(test_idx), len(fake_idx)))
    dou_cal, dou_real, dou_fake = iapl.qs_subset(paired.dou_path(case, seed), *positions)
    qs_cal, qs_real, qs_fake = iapl.qs_subset(qs_path, *positions)
    dou_test = np.concatenate([dou_real, dou_fake])
    qs_test = np.concatenate([qs_real, qs_fake])
    pvalues = [upper_tail_pvalues(cal, test) for cal, test in
               ((dou_cal, dou_test), (qs_cal, qs_test))]
    evalues = [conformal_evalues(values) for values in pvalues]
    safe = merge_evalues(evalues, [0.5, 0.5])
    iapl_test = np.load(os.path.join(iapl.OUT, "evaluations", f"{case}_seed{seed}.npz"))["test"]
    y = np.array([0] * n_real + [1] * n_fake)
    scores = {"SAFE": safe, "DoU": dou_test, "QS": qs_test, "IAPL": iapl_test}
    np.savez(os.path.join(OUT, f"{case}_seed{seed}.npz"), y=y, safe=safe, dou=dou_test,
             qs=qs_test, iapl=iapl_test, p_dou=pvalues[0], p_qs=pvalues[1],
             e_dou=evalues[0], e_qs=evalues[1])
    return y, scores


def evaluate():
    os.makedirs(OUT, exist_ok=True)
    results = {"config": {
        "seeds": SEEDS, "protocol": "IAPL official random subsets; identical calibration/test positions for all methods; fixed equal SAFE weights",
        "GO": "codec SAFE-IAPL>=+0.02 with 3/3 positive CI; seven SAFE-IAPL>=-0.005 with 3/3 CI lower>-0.005; main SAFE-IAPL>=-0.005",
    }, "cases": {}, "groups": {}}
    cache = {}
    for case in sorted({spec[0] for seed in SEEDS for spec in iapl.specs(iapl.GROUPS, seed)}):
        for seed in SEEDS:
            y, scores = compute(case, seed)
            cache[case, seed] = (y, scores)
            results["cases"].setdefault(case, {})[str(seed)] = {
                method: metrics(y, values) for method, values in scores.items()}
        print(f"computed {case}", flush=True)
    for group in GROUPS:
        cases = [case for case, seed in cache if group_of(case) == group]
        cases = sorted(set(cases))
        group_result = {"cases": cases, "seeds": {}}
        for seed in SEEDS:
            entries = {case: cache[case, seed] for case in cases}
            seed_result = {}
            for method in ("SAFE", "DoU", "QS", "IAPL"):
                seed_result[method] = {"macro_AUROC": float(np.mean([
                    roc_auc_score(entry[0], entry[1][method]) for entry in entries.values()]))}
            for baseline, bootstrap_prefix in (("IAPL", 281), ("DoU", 282), ("QS", 283)):
                paired_entries = {case: (entry[0], entry[1]["SAFE"], entry[1][baseline])
                                  for case, entry in entries.items()}
                paired_function = paired_boot_macro_fast
                if len({len(values[0]) for values in paired_entries.values()}) > 1:
                    from analysis.carf_a import paired_boot_macro
                    paired_function = paired_boot_macro
                delta, interval = paired_function(
                    paired_entries, n_boot=2000, seed=bootstrap_prefix * 1000 + seed)
                seed_result[f"SAFE_minus_{baseline}"] = {"delta": delta, "CI95": interval}
            group_result["seeds"][str(seed)] = seed_result
        summary = {}
        for method in ("SAFE", "DoU", "QS", "IAPL"):
            values = [group_result["seeds"][str(seed)][method]["macro_AUROC"] for seed in SEEDS]
            summary[method] = float(np.mean(values))
        group_result["summary"] = summary
        results["groups"][group] = group_result
    codec = results["groups"]["codec_matched"]
    seven = results["groups"]["seven"]
    main = results["groups"]["main"]
    codec_positive = sum(codec["seeds"][str(seed)]["SAFE_minus_IAPL"]["CI95"][0] > 0 for seed in SEEDS)
    seven_noninferior = sum(seven["seeds"][str(seed)]["SAFE_minus_IAPL"]["CI95"][0] > -0.005
                            for seed in SEEDS)
    decision = {
        "codec_mean_SAFE_minus_IAPL": codec["summary"]["SAFE"] - codec["summary"]["IAPL"],
        "codec_positive_CI_seeds": codec_positive,
        "seven_mean_SAFE_minus_IAPL": seven["summary"]["SAFE"] - seven["summary"]["IAPL"],
        "seven_CI_noninferior_seeds": seven_noninferior,
        "main_mean_SAFE_minus_IAPL": main["summary"]["SAFE"] - main["summary"]["IAPL"],
    }
    decision["GO"] = bool(decision["codec_mean_SAFE_minus_IAPL"] >= 0.02 and codec_positive == 3
                          and decision["seven_mean_SAFE_minus_IAPL"] >= -0.005 and seven_noninferior == 3
                          and decision["main_mean_SAFE_minus_IAPL"] >= -0.005)
    results["decision"] = decision
    with open(os.path.join(OUT, "safe_evidence_iapl.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"groups": {group: results["groups"][group]["summary"] for group in GROUPS},
                      "decision": decision}, indent=2), flush=True)


if __name__ == "__main__":
    evaluate()
