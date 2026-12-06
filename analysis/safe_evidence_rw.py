"""SAFE-RW：冻结独立源权重后的 codec、七家族与 V2 验证。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import safe_evidence_p0 as p0  # noqa: E402
from analysis import safe_evidence_seven as seven  # noqa: E402
from analysis import safe_evidence_v2 as v2  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_rw")


def cases_for(group):
    if group == "codec":
        return p0.SEEDS, p0.LABELS, lambda case, seed: os.path.join(p0.OUT, f"scores_{case}_seed{seed}.npz")
    if group == "seven":
        return seven.SEEDS, seven.TARGETS, lambda case, seed: os.path.join(seven.OUT, f"scores_{case}_seed{seed}.npz")
    if group in ("v2_original", "v2_v2"):
        calibration = group.removeprefix("v2_")
        return v2.SEEDS, (calibration,), lambda case, seed: os.path.join(v2.OUT, f"scores_{case}_seed{seed}.npz")
    raise ValueError(group)


def evaluate_group(group, weights):
    seeds, cases, path_for = cases_for(group)
    results = {"seeds": {}}
    for seed in seeds:
        weight = weights[str(seed)]["dou_weight"]
        entries, per_case = {}, {}
        for case in cases:
            data = np.load(path_for(case, seed))
            rw = weight * data["e_dou"] + (1 - weight) * data["e_qs"]
            y = data["y"]
            per_case[case] = {"SAFE-RW": float(roc_auc_score(y, rw)),
                              "SAFE": float(roc_auc_score(y, data["safe"])),
                              "DoU": float(roc_auc_score(y, data["dou"]))}
            entries[case] = (y, rw, data["safe"], data["dou"])
            np.savez(os.path.join(OUT, f"rw_{group}_{case}_seed{seed}.npz"),
                     y=y, rw=rw, safe=data["safe"], dou=data["dou"], dou_weight=weight)
        seed_result = {"per_case": per_case}
        for index, method in ((1, "SAFE-RW"), (2, "SAFE"), (3, "DoU")):
            seed_result[method] = float(np.mean([roc_auc_score(entry[0], entry[index])
                                                 for entry in entries.values()]))
        for name, baseline_index, offset in (("RW_minus_SAFE", 2, 301000), ("RW_minus_DoU", 3, 302000)):
            delta, interval = paired_boot_macro_fast(
                {case: (entry[0], entry[1], entry[baseline_index]) for case, entry in entries.items()},
                n_boot=2000, seed=offset + seed)
            seed_result[name] = {"delta": delta, "CI95": interval}
        results["seeds"][str(seed)] = seed_result
    summary = {}
    for method in ("SAFE-RW", "SAFE", "DoU"):
        summary[method] = {
            "macro_mean": float(np.mean([results["seeds"][str(seed)][method] for seed in seeds])),
            "per_case": {case: float(np.mean([results["seeds"][str(seed)]["per_case"][case][method]
                                              for seed in seeds])) for case in cases},
        }
        summary[method]["worst_case"] = min(summary[method]["per_case"].values())
    results["summary"] = summary
    return results


def main():
    os.makedirs(OUT, exist_ok=True)
    source = json.load(open(os.path.join(OUT, "safe_evidence_rw_source.json")))
    weights = source["seeds"]
    results = {"config": {
        "protocol": "source-frozen robust log-wealth weights; identical SAFE archives; no test weight selection",
        "GO": "codec RW>=equal+0.005 and worst>=equal-0.005; seven RW>=equal-0.005; V2 RW>=DoU-0.005 with >=4/5 CI lower>-0.005",
        "weights": weights,
    }, "groups": {}}
    for group in ("codec", "seven", "v2_original", "v2_v2"):
        results["groups"][group] = evaluate_group(group, weights)
        print(group, results["groups"][group]["summary"], flush=True)
    codec, seven_result, v2_result = (results["groups"][name] for name in ("codec", "seven", "v2_v2"))
    v2_noninferior = sum(v2_result["seeds"][str(seed)]["RW_minus_DoU"]["CI95"][0] > -0.005
                         for seed in v2.SEEDS)
    decision = {
        "codec_RW_minus_SAFE": codec["summary"]["SAFE-RW"]["macro_mean"] - codec["summary"]["SAFE"]["macro_mean"],
        "codec_worst_RW_minus_SAFE": codec["summary"]["SAFE-RW"]["worst_case"] - codec["summary"]["SAFE"]["worst_case"],
        "seven_RW_minus_SAFE": seven_result["summary"]["SAFE-RW"]["macro_mean"] - seven_result["summary"]["SAFE"]["macro_mean"],
        "v2_RW_minus_DoU": v2_result["summary"]["SAFE-RW"]["macro_mean"] - v2_result["summary"]["DoU"]["macro_mean"],
        "v2_CI_noninferior_seeds": v2_noninferior,
    }
    decision["GO"] = bool(decision["codec_RW_minus_SAFE"] >= 0.005
                          and decision["codec_worst_RW_minus_SAFE"] >= -0.005
                          and decision["seven_RW_minus_SAFE"] >= -0.005
                          and decision["v2_RW_minus_DoU"] >= -0.005 and v2_noninferior >= 4)
    results["decision"] = decision
    with open(os.path.join(OUT, "safe_evidence_rw.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
