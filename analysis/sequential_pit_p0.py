"""SPIT P0：严格排除 LlamaGen 的序列概率积分变换检测。"""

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
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.sequential_pit import ks_uniformity, randomized_pit  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "sequential_pit_p0")
FEATURES = os.path.join(OUT, "features")
MODELS = tuple(model for model in protocol.UNKNOWN_BANK
               if model in os.environ.get("PIT_MODELS", ",".join(protocol.UNKNOWN_BANK)).split(","))
N = int(os.environ.get("PIT_N", "64"))
EXTRACT_ONLY = os.environ.get("PIT_EXTRACT_ONLY", "0") == "1"


def selected_indices():
    rng = np.random.RandomState(20261203)
    return {
        "arf_val_real": np.sort(rng.choice(protocol.N_REAL, N, replace=False)),
        "arf_val_fake": np.sort(rng.choice(protocol.N_FAKE, N, replace=False)),
    }


def feature_path(dataset, model):
    return os.path.join(FEATURES, f"dataset={dataset}_model={model}.pt")


@torch.inference_mode()
def extract(model, model_index):
    if "PIT_GPU" in os.environ:
        os.environ["DART_GPU"] = os.environ["PIT_GPU"]
    protocol.c2i.acquire_gpu()
    wrapper = protocol.c2i.load_model_wrapper(model)
    paths, conditions = protocol.source_data()
    indices = selected_indices()
    try:
        for dataset_index, dataset in enumerate(protocol.DATASETS):
            path = feature_path(dataset, model)
            if os.path.exists(path):
                cached = torch.load(path, map_location="cpu", weights_only=False)
                if len(cached["pit"]) == N:
                    continue
            selected = indices[dataset]
            loader = DataLoader(protocol.ConditionalImages(
                [paths[dataset][index] for index in selected],
                conditions[dataset][selected], wrapper.transform),
                batch_size=1, num_workers=2, pin_memory=True)
            rows = []
            for batch_index, (images, condition) in enumerate(loader):
                images = images.to(wrapper.device, non_blocking=True)
                condition = condition.to(wrapper.device, non_blocking=True)
                gt = wrapper.get_gt_idx(image_B3HW=images)["gt_idx_BL"]
                logits = wrapper.get_logits(gt_idx_BL=gt, condition_B=condition)["cond_logits_BLX"]
                rng = np.random.default_rng(np.random.SeedSequence(
                    [20261204, model_index, dataset_index, int(selected[batch_index])]))
                uniforms = torch.from_numpy(rng.random(tuple(gt.shape), dtype=np.float32))
                pit = randomized_pit(logits, gt, uniforms)
                rows.append({"pit": pit.cpu(), "ks": ks_uniformity(pit).cpu()})
                print(f"{model}/{dataset}: {batch_index + 1}/{N}", flush=True)
            output = {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
            if not torch.isfinite(output["pit"]).all() or not torch.isfinite(output["ks"]).all():
                raise ValueError(f"non-finite SPIT features: {dataset}/{model}")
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
    bank_pit, bank_prada = [], []
    for model in MODELS:
        scores = {}
        for dataset in protocol.DATASETS:
            data = torch.load(feature_path(dataset, model), map_location="cpu", weights_only=False)
            scores[dataset] = -data["ks"].numpy()
        spit_score = np.concatenate([scores["arf_val_real"], scores["arf_val_fake"]])
        prada_values = []
        for dataset in protocol.DATASETS:
            features = torch.load(protocol.feature_path(dataset, model), map_location="cpu", weights_only=False)
            prada_values.append(prada.prada_score(features, model)[indices[dataset]])
        prada_score = np.concatenate(prada_values)
        per_model[model] = {
            "SPIT_AUROC": float(roc_auc_score(y, spit_score)),
            "PRADA_AUROC": float(roc_auc_score(y, prada_score)),
        }
        bank_pit.append(spit_score)
        bank_prada.append(prada_score)
        np.savez(os.path.join(OUT, f"scores_{model}.npz"), y=y, spit=spit_score, prada=prada_score)
    spit_score = np.max(np.stack(bank_pit, axis=1), axis=1)
    prada_score = np.max(np.stack(bank_prada, axis=1), axis=1)
    delta, interval = paired_boot_macro_fast(
        {"LlamaGen": (y, spit_score, prada_score)}, n_boot=2000, seed=241204)
    result = {
        "config": {
            "n_per_class": N, "models": MODELS, "protocol": "strict LlamaGen exclusion; conditional randomized PIT; negative bank-minimum normalized KS",
            "GO": "bank AUROC>0.65, SPIT-PRADA>0.05 and paired 95% CI lower>0",
        },
        "per_model": per_model,
        "bank": {"SPIT_AUROC": float(roc_auc_score(y, spit_score)),
                 "PRADA_AUROC": float(roc_auc_score(y, prada_score)),
                 "delta": delta, "CI95": interval},
    }
    result["decision"] = {"GO": bool(result["bank"]["SPIT_AUROC"] > 0.65
                                     and delta > 0.05 and interval[0] > 0)}
    np.savez(os.path.join(OUT, "scores_bank.npz"), y=y, spit=spit_score, prada=prada_score)
    with open(os.path.join(OUT, "sequential_pit_p0.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)


def main():
    os.makedirs(FEATURES, exist_ok=True)
    for model in MODELS:
        extract(model, protocol.UNKNOWN_BANK.index(model))
    if not EXTRACT_ONLY:
        evaluate()


if __name__ == "__main__":
    main()
