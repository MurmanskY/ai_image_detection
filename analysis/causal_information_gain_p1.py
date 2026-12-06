"""P1：CIGS 曲率的独立随机子集、三 seed、三家族预注册复证。"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import causal_information_gain_p0 as p0  # noqa: E402
from analysis import coverage_dropout_external_families as three  # noqa: E402
from analysis import scale_p0 as prada  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "causal_information_gain_p1")
SEEDS = (0, 1, 2)
N_MAIN = 256


def evaluate_features(features, model, indices):
    lengths = features.get("scale_lengths") or [features["cond_gt_llh_BL"].shape[1]]
    diff = (features["cond_gt_llh_BL"] - features["uncond_gt_llh_BL"]).float().numpy()[indices]
    return p0.curve_features(diff, lengths)["curvature"], prada.prada_score(features, model)[indices]


def evaluate_main(seed):
    rng = np.random.RandomState(20261203 + seed)
    real_idx = np.sort(rng.choice(protocol.N_REAL, N_MAIN, replace=False))
    fake_idx = np.sort(rng.choice(protocol.N_FAKE, N_MAIN, replace=False))
    output = {}
    for model in protocol.UNKNOWN_BANK:
        features = torch.load(protocol.feature_path("arf_val_real", model), map_location="cpu", weights_only=False)
        real_curve, real_prada = evaluate_features(features, model, real_idx)
        features = torch.load(protocol.feature_path("arf_val_fake", model), map_location="cpu", weights_only=False)
        fake_curve, fake_prada = evaluate_features(features, model, fake_idx)
        y = np.array([0] * N_MAIN + [1] * N_MAIN)
        output[model] = {"y": y, "curvature": np.concatenate([real_curve, fake_curve]),
                         "raw_prada": np.concatenate([real_prada, fake_prada])}
    return output


def evaluate_p3(target, seed):
    root = os.path.join(PROJ, "outputs", "format_control", "provenance", "features", f"{target}_seed{seed}")
    output = {}
    for model in three.base.BANKS[target]:
        real_path = os.path.join(root, f"dataset=arf_val_real_model={model}.pt")
        fake_path = os.path.join(root, f"dataset=arf_val_fake_model={model}.pt")
        real_features = torch.load(real_path, map_location="cpu", weights_only=False)
        fake_features = torch.load(fake_path, map_location="cpu", weights_only=False)
        real_idx = np.arange(len(real_features["cond_gt_llh_BL"]))
        fake_idx = np.arange(len(fake_features["cond_gt_llh_BL"]))
        real_curve, real_prada = evaluate_features(real_features, model, real_idx)
        fake_curve, fake_prada = evaluate_features(fake_features, model, fake_idx)
        output[model] = {"y": np.array([0] * len(real_curve) + [1] * len(fake_curve)),
                         "curvature": np.concatenate([real_curve, fake_curve]),
                         "raw_prada": np.concatenate([real_prada, fake_prada])}
    return output


def summarize(entries):
    auroc = float(np.mean([roc_auc_score(entry["y"], entry["curvature"]) for entry in entries]))
    prada_auc = float(np.mean([roc_auc_score(entry["y"], entry["raw_prada"]) for entry in entries]))
    delta, interval = paired_boot_macro_fast(
        {str(index): (entry["y"], entry["curvature"], entry["raw_prada"])
         for index, entry in enumerate(entries)}, n_boot=2000, seed=221000)
    return {"CIGS_AUROC": auroc, "PRADA_AUROC": prada_auc,
            "delta": delta, "CI95": interval}


def main():
    os.makedirs(OUT, exist_ok=True)
    output = {"config": {"seeds": SEEDS, "n_main_per_class": N_MAIN,
                         "protocol": "independent random subsets; 3 seeds; CIGS curvature vs same-image PRADA",
                         "GO": "mean delta>0.02 and at least 2/3 bootstrap CIs positive for main and P3 macro"}, "seeds": {}}
    deltas = {"main": [], "p3": []}
    for seed in SEEDS:
        main_entries = list(evaluate_main(seed).values())
        main_summary = summarize(main_entries)
        p3_entries = [evaluate_p3(target, seed)[model] for target in three.TARGETS for model in three.base.BANKS[target]]
        p3_summary = summarize(p3_entries)
        output["seeds"][str(seed)] = {"main": main_summary, "p3": p3_summary}
        for name, entries, summary in (("main", main_entries, main_summary), ("p3", p3_entries, p3_summary)):
            deltas[name].append(summary["delta"])
            for index, entry in enumerate(entries):
                np.savez(os.path.join(OUT, f"{name}_seed{seed}_{index}.npz"), **entry)
        print(f"seed={seed} main={main_summary} p3={p3_summary}", flush=True)
    positive = {name: sum(output["seeds"][str(seed)][name]["CI95"][0] > 0
                          for seed in SEEDS) for name in ("main", "p3")}
    decision = {name: {"mean_delta": float(np.mean(deltas[name])), "positive_CI_seeds": positive[name],
                       "GO": bool(np.mean(deltas[name]) > 0.02 and positive[name] >= 2)}
                for name in ("main", "p3")}
    output["decision"] = decision
    with open(os.path.join(OUT, "causal_information_gain_p1.json"), "w") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
