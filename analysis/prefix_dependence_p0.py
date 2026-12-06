"""PAD P0：前缀条件 PIT 的序列相关性与 SPIT/PRADA 对照。"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import scale_p0 as prada  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.prefix_dependence import lag1_abs_correlation  # noqa: E402

SPIT = os.path.join(PROJ, "outputs", "sequential_pit_p0")
OUT = os.path.join(PROJ, "outputs", "prefix_dependence_p0")
MODELS = protocol.UNKNOWN_BANK
N = 64


def selected_indices():
    rng = np.random.RandomState(20261203)
    return {"arf_val_real": np.sort(rng.choice(protocol.N_REAL, N, replace=False)),
            "arf_val_fake": np.sort(rng.choice(protocol.N_FAKE, N, replace=False))}


def evaluate():
    indices = selected_indices()
    y = np.array([0] * N + [1] * N)
    per_model = {}
    bank = {method: [] for method in ("PAD", "SPIT", "cond_llh", "PRADA")}
    for model in MODELS:
        scores = {method: [] for method in bank}
        for dataset in protocol.DATASETS:
            data = torch.load(os.path.join(SPIT, "features", f"dataset={dataset}_model={model}.pt"),
                              map_location="cpu", weights_only=False)
            dependence = lag1_abs_correlation(data["pit"].numpy())
            features = torch.load(protocol.feature_path(dataset, model), map_location="cpu", weights_only=False)
            idx = indices[dataset]
            scores["PAD"].append(-dependence)
            scores["SPIT"].append(-data["ks"].numpy())
            scores["cond_llh"].append(features["cond_gt_llh_BL"].float().numpy()[idx].mean(axis=1))
            scores["PRADA"].append(prada.prada_score(features, model)[idx])
        per_model[model] = {}
        for method in bank:
            scores[method] = np.concatenate(scores[method])
            per_model[model][method] = float(roc_auc_score(y, scores[method]))
            bank[method].append(scores[method])
        np.savez(os.path.join(OUT, f"scores_{model}.npz"), y=y, **scores)
        print(model, per_model[model], flush=True)
    bank = {method: np.max(np.stack(values, axis=1), axis=1) for method, values in bank.items()}
    result = {"config": {
        "n_per_class": N, "models": MODELS,
        "protocol": "same cached randomized conditional PIT; negative absolute lag-1 Pearson correlation; strict LlamaGen exclusion",
        "GO": "bank PAD AUROC>=0.75; PAD-PRADA>=0.05 and PAD-SPIT>=0.02 with both paired 95% CI lower>0",
    }, "per_model": per_model, "bank": {}, "comparisons": {}}
    for method, values in bank.items():
        result["bank"][method] = float(roc_auc_score(y, values))
    for baseline, offset in (("PRADA", 331000), ("SPIT", 332000)):
        delta, interval = paired_boot_macro_fast(
            {"LlamaGen": (y, bank["PAD"], bank[baseline])}, n_boot=2000, seed=offset)
        result["comparisons"][f"PAD_minus_{baseline}"] = {"delta": delta, "CI95": interval}
    np.savez(os.path.join(OUT, "scores_bank.npz"), y=y, **bank)
    result["decision"] = {"GO": bool(
        result["bank"]["PAD"] >= 0.75
        and result["comparisons"]["PAD_minus_PRADA"]["delta"] >= 0.05
        and result["comparisons"]["PAD_minus_SPIT"]["delta"] >= 0.02
        and result["comparisons"]["PAD_minus_PRADA"]["CI95"][0] > 0
        and result["comparisons"]["PAD_minus_SPIT"]["CI95"][0] > 0)}
    with open(os.path.join(OUT, "prefix_dependence_p0.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    evaluate()


if __name__ == "__main__":
    main()
