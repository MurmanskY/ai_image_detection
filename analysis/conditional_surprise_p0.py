"""CTS P0：严格排除 LlamaGen 的条件标准化 surprise。"""

import gc
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import scale_p0 as prada  # noqa: E402
from analysis.conditional_surprise import conditional_surprise  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "conditional_surprise_p0")
FEATURES = os.path.join(OUT, "features")
MODELS = tuple(model for model in protocol.UNKNOWN_BANK
               if model in os.environ.get("CTS_MODELS", ",".join(protocol.UNKNOWN_BANK)).split(","))
N = int(os.environ.get("CTS_N", "64"))
EXTRACT_ONLY = os.environ.get("CTS_EXTRACT_ONLY", "0") == "1"


def selected_indices():
    rng = np.random.RandomState(20261203)
    return {"arf_val_real": np.sort(rng.choice(protocol.N_REAL, N, replace=False)),
            "arf_val_fake": np.sort(rng.choice(protocol.N_FAKE, N, replace=False))}


def feature_path(dataset, model):
    return os.path.join(FEATURES, f"dataset={dataset}_model={model}.pt")


@torch.inference_mode()
def extract(model):
    if "CTS_GPU" in os.environ:
        os.environ["DART_GPU"] = os.environ["CTS_GPU"]
    protocol.c2i.acquire_gpu()
    wrapper = protocol.c2i.load_model_wrapper(model)
    paths, conditions = protocol.source_data()
    indices = selected_indices()
    try:
        for dataset in protocol.DATASETS:
            path = feature_path(dataset, model)
            if os.path.exists(path):
                cached = torch.load(path, map_location="cpu", weights_only=False)
                if len(cached["cts"]) == N:
                    continue
            selected = indices[dataset]
            loader = DataLoader(protocol.ConditionalImages(
                [paths[dataset][index] for index in selected], conditions[dataset][selected], wrapper.transform),
                batch_size=1, num_workers=2, pin_memory=True)
            rows = []
            for batch_index, (images, condition) in enumerate(loader):
                images = images.to(wrapper.device, non_blocking=True)
                condition = condition.to(wrapper.device, non_blocking=True)
                gt = wrapper.get_gt_idx(image_B3HW=images)["gt_idx_BL"]
                logits = wrapper.get_logits(gt_idx_BL=gt, condition_B=condition)["cond_logits_BLX"]
                surprise, mean, variance = conditional_surprise(logits, gt)
                rows.append({"surprise": surprise.cpu(), "mean": mean.cpu(), "variance": variance.cpu(),
                             "cts": surprise.mean(dim=1).cpu()})
                if (batch_index + 1) % 8 == 0 or batch_index + 1 == N:
                    print(f"{model}/{dataset}: {batch_index + 1}/{N}", flush=True)
            output = {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
            assert torch.isfinite(output["cts"]).all()
            torch.save(output, path + ".tmp")
            os.replace(path + ".tmp", path)
    finally:
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()


def evaluate():
    indices = selected_indices()
    y = np.array([0] * N + [1] * N)
    per_model = {}
    bank = {method: [] for method in ("CTS", "cond_llh", "PRADA")}
    for model in MODELS:
        scores = {method: [] for method in bank}
        for dataset in protocol.DATASETS:
            data = torch.load(feature_path(dataset, model), map_location="cpu", weights_only=False)
            features = torch.load(protocol.feature_path(dataset, model), map_location="cpu", weights_only=False)
            idx = indices[dataset]
            scores["CTS"].append(data["cts"].numpy())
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
        "protocol": "strict LlamaGen exclusion; per-token conditional standardized log-probability surprise; bank-max mean z",
        "GO": "bank CTS AUROC>=0.75; CTS-cond_llh>=0.02 and CTS-PRADA>=0.05 with both paired 95% CI lower>0",
    }, "per_model": per_model, "bank": {}, "comparisons": {}}
    for method, values in bank.items():
        result["bank"][method] = float(roc_auc_score(y, values))
    for baseline, offset in (("cond_llh", 341000), ("PRADA", 342000)):
        delta, interval = paired_boot_macro_fast(
            {"LlamaGen": (y, bank["CTS"], bank[baseline])}, n_boot=2000, seed=offset)
        result["comparisons"][f"CTS_minus_{baseline}"] = {"delta": delta, "CI95": interval}
    np.savez(os.path.join(OUT, "scores_bank.npz"), y=y, **bank)
    result["decision"] = {"GO": bool(
        result["bank"]["CTS"] >= 0.75
        and result["comparisons"]["CTS_minus_cond_llh"]["delta"] >= 0.02
        and result["comparisons"]["CTS_minus_PRADA"]["delta"] >= 0.05
        and result["comparisons"]["CTS_minus_cond_llh"]["CI95"][0] > 0
        and result["comparisons"]["CTS_minus_PRADA"]["CI95"][0] > 0)}
    with open(os.path.join(OUT, "conditional_surprise_p0.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)


def main():
    os.makedirs(FEATURES, exist_ok=True)
    for model in MODELS:
        extract(model)
    if not EXTRACT_ONLY:
        evaluate()


if __name__ == "__main__":
    main()
