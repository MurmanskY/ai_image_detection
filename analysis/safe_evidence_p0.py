"""SAFE P0：DoU 与 QS 的固定等权 split-conformal e-value 合并。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_official as dou  # noqa: E402
from analysis import qs_codec_robustness as codec  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.safe_evidence import conformal_evalues, merge_evalues, upper_tail_pvalues  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_p0")
SEEDS = codec.protocol.SEEDS
LABELS = ("original",) + tuple(f"jpeg{quality}" for quality in codec.CODECS)


def paths(label, seed):
    calibration = "original" if label == "original" else "codec"
    return (
        os.path.join(dou.OUT, "codec", f"evaluation_{label}_{calibration}_seed{seed}.npz"),
        os.path.join(codec.OUT, f"scores_{label}_quantile_{calibration}_seed{seed}.npz"),
    )


def evaluate():
    results = {"config": {
        "seeds": SEEDS, "codecs": LABELS, "experts": ("DoU", "QS"),
        "protocol": "identical 500 real calibration/500 real test/300 fake test; fixed equal weights; exponent=0.5",
        "GO": "mean SAFE-DoU>=-0.005; worst-codec SAFE>=best-expert worst+0.01; >=3/5 paired CI lower>-0.02 vs DoU",
    }, "seeds": {}}
    macro_deltas = {name: [] for name in ("SAFE_minus_DoU", "SAFE_minus_QS")}
    for seed in SEEDS:
        entries = {}
        seed_result = {"per_codec": {}}
        for label in LABELS:
            dou_path, qs_path = paths(label, seed)
            dou_data, qs_data = np.load(dou_path), np.load(qs_path)
            assert np.array_equal(dou_data["y"], qs_data["y"])
            assert np.array_equal(dou_data["external_cal_idx"], qs_data["external_cal_idx"])
            assert np.array_equal(dou_data["external_test_idx"], qs_data["external_test_idx"])
            pvalues = [upper_tail_pvalues(data["cal"], data["test"]) for data in (dou_data, qs_data)]
            evalues = [conformal_evalues(values) for values in pvalues]
            safe = merge_evalues(evalues, [0.5, 0.5])
            y = dou_data["y"]
            scores = {"SAFE": safe, "DoU": dou_data["test"], "QS": qs_data["test"]}
            seed_result["per_codec"][label] = {
                method: {"AUROC": float(roc_auc_score(y, values)),
                         "real_evalue_mean": float(values[:500].mean()) if method == "SAFE" else None}
                for method, values in scores.items()
            }
            entries[label] = (y, safe, dou_data["test"], qs_data["test"])
            np.savez(os.path.join(OUT, f"scores_{label}_seed{seed}.npz"),
                     y=y, safe=safe, dou=dou_data["test"], qs=qs_data["test"],
                     p_dou=pvalues[0], p_qs=pvalues[1], e_dou=evalues[0], e_qs=evalues[1])
        for method_index, method in ((1, "SAFE"), (2, "DoU"), (3, "QS")):
            seed_result[method] = {"macro_AUROC": float(np.mean([
                roc_auc_score(entry[0], entry[method_index]) for entry in entries.values()]))}
        for name, baseline_index, bootstrap_seed in (
                ("SAFE_minus_DoU", 2, 251200 + seed), ("SAFE_minus_QS", 3, 252200 + seed)):
            delta, interval = paired_boot_macro_fast(
                {label: (entry[0], entry[1], entry[baseline_index]) for label, entry in entries.items()},
                n_boot=2000, seed=bootstrap_seed)
            seed_result[name] = {"delta": delta, "CI95": interval}
            macro_deltas[name].append(delta)
        results["seeds"][str(seed)] = seed_result
        print(f"seed={seed} {seed_result['SAFE']} {seed_result['DoU']} {seed_result['QS']}", flush=True)
    summary = {}
    for method in ("SAFE", "DoU", "QS"):
        macro = [results["seeds"][str(seed)][method]["macro_AUROC"] for seed in SEEDS]
        per_codec = {label: float(np.mean([
            results["seeds"][str(seed)]["per_codec"][label][method]["AUROC"] for seed in SEEDS]))
            for label in LABELS}
        summary[method] = {"macro_mean": float(np.mean(macro)), "per_codec": per_codec,
                           "worst_codec": min(per_codec.values())}
    best_worst = max(summary["DoU"]["worst_codec"], summary["QS"]["worst_codec"])
    ci_noninferior = sum(results["seeds"][str(seed)]["SAFE_minus_DoU"]["CI95"][0] > -0.02
                         for seed in SEEDS)
    decision = {"mean_SAFE_minus_DoU": summary["SAFE"]["macro_mean"] - summary["DoU"]["macro_mean"],
                "mean_SAFE_minus_QS": summary["SAFE"]["macro_mean"] - summary["QS"]["macro_mean"],
                "best_expert_worst_codec": best_worst, "CI_noninferior_seeds": ci_noninferior}
    decision["GO"] = bool(decision["mean_SAFE_minus_DoU"] >= -0.005
                          and summary["SAFE"]["worst_codec"] >= best_worst + 0.01
                          and ci_noninferior >= 3)
    results["summary"], results["decision"] = summary, decision
    with open(os.path.join(OUT, "safe_evidence_p0.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"summary": summary, "decision": decision}, indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    evaluate()


if __name__ == "__main__":
    main()
