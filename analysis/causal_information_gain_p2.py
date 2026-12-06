"""P2：CIGS 在 ARF 七家族上的宏平均与 QS 对照。"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis import causal_information_gain_p1 as p1  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "causal_information_gain_p2")
SEEDS = fc.iapl.SEEDS


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {"config": {"seeds": SEEDS, "protocol": "same seven-family lossless-PNG subsets; CIGS vs PRADA and QS",
                          "GO": "CIGS minus PRADA >0.02 with at least 2/3 CI positive; QS comparison descriptive"}, "seeds": {}}
    for seed in SEEDS:
        entries = []
        for metadata in fc.cases(seed):
            if metadata["group"] != "seven":
                continue
            case = metadata["case"]
            root = os.path.join(PROJ, "outputs", "format_control", "provenance", "features", f"{case}_seed{seed}")
            per_model = {}
            for model in metadata["bank"]:
                real_features = torch.load(os.path.join(root, f"dataset=real_model={model}.pt"), map_location="cpu", weights_only=False)
                fake_features = torch.load(os.path.join(root, f"dataset=fake_model={model}.pt"), map_location="cpu", weights_only=False)
                real_idx = np.arange(metadata["n_cal"], metadata["n_cal"] + metadata["n_real"])
                fake_idx = np.arange(metadata["n_fake"])
                assert len(real_features["cond_gt_llh_BL"]) == metadata["n_cal"] + metadata["n_real"]
                assert len(fake_features["cond_gt_llh_BL"]) == metadata["n_fake"]
                real_curve, real_prada = p1.evaluate_features(real_features, model, real_idx)
                fake_curve, fake_prada = p1.evaluate_features(fake_features, model, fake_idx)
                per_model[model] = {"curvature": np.concatenate([real_curve, fake_curve]),
                                    "raw_prada": np.concatenate([real_prada, fake_prada])}
            y = np.array([0] * metadata["n_real"] + [1] * metadata["n_fake"])
            qs = np.load(os.path.join(PROJ, "outputs", "format_control", "provenance", "scores", f"qs_{case}_seed{seed}.npz"))["test"]
            entries.append({"case": case, "y": y, "models": per_model, "qs": qs})
        seed_result = {}
        for method in ("cigs", "prada", "qs"):
            per_case = {}
            for entry in entries:
                if method == "qs":
                    scores = entry["qs"]
                else:
                    key = "curvature" if method == "cigs" else "raw_prada"
                    scores = np.max(np.stack([entry["models"][model][key] for model in entry["models"]], axis=1), axis=1)
                per_case[entry["case"]] = float(roc_auc_score(entry["y"], scores))
                if method != "qs":
                    entry.setdefault(method, {})[entry["case"]] = scores
            seed_result[method] = {"macro_AUROC": float(np.mean(list(per_case.values()))), "per_case": per_case}
        delta_prada, ci_prada = paired_boot_macro_fast(
            {entry["case"]: (entry["y"], entry["cigs"][entry["case"]],
                             np.max(np.stack([entry["models"][model]["raw_prada"] for model in entry["models"]], axis=1), axis=1))
             for entry in entries}, n_boot=2000, seed=231000 + seed)
        delta_qs, ci_qs = paired_boot_macro_fast(
            {entry["case"]: (entry["y"], entry["cigs"][entry["case"]], entry["qs"])
             for entry in entries}, n_boot=2000, seed=232000 + seed)
        seed_result["CIGS_minus_PRADA"] = {"delta": delta_prada, "CI95": ci_prada}
        seed_result["CIGS_minus_QS"] = {"delta": delta_qs, "CI95": ci_qs}
        results["seeds"][str(seed)] = seed_result
        for entry in entries:
            np.savez(os.path.join(OUT, f"{entry['case']}_seed{seed}.npz"),
                     y=entry["y"], cigs=entry["cigs"][entry["case"]], qs=entry["qs"],
                     **{f"prada_{model}": entry["models"][model]["raw_prada"] for model in entry["models"]})
        print(f"seed={seed} {seed_result}", flush=True)
    mean_delta = float(np.mean([results["seeds"][str(seed)]["CIGS_minus_PRADA"]["delta"] for seed in SEEDS]))
    positive = sum(results["seeds"][str(seed)]["CIGS_minus_PRADA"]["CI95"][0] > 0 for seed in SEEDS)
    results["decision"] = {"mean_delta": mean_delta, "positive_CI_seeds": positive,
                           "GO": bool(mean_delta > 0.02 and positive >= 2)}
    with open(os.path.join(OUT, "causal_information_gain_p2.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["decision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
