"""DAC P0：严格排除 LlamaGen 的离散不动点证书。"""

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
from analysis.discrete_attractor import token_flip_rate  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "discrete_attractor_p0")
FEATURES = os.path.join(OUT, "features")
MODELS = tuple(model for model in protocol.UNKNOWN_BANK
               if model in os.environ.get("DAC_MODELS", ",".join(protocol.UNKNOWN_BANK)).split(","))
N = int(os.environ.get("DAC_N", "64"))
EXTRACT_ONLY = os.environ.get("DAC_EXTRACT_ONLY", "0") == "1"


def selected_indices():
    rng = np.random.RandomState(20261203)
    return {"arf_val_real": np.sort(rng.choice(protocol.N_REAL, N, replace=False)),
            "arf_val_fake": np.sort(rng.choice(protocol.N_FAKE, N, replace=False))}


def feature_path(dataset, model):
    return os.path.join(FEATURES, f"dataset={dataset}_model={model}.pt")


@torch.inference_mode()
def extract(model):
    if "DAC_GPU" in os.environ:
        os.environ["DART_GPU"] = os.environ["DAC_GPU"]
    protocol.c2i.acquire_gpu()
    wrapper = protocol.c2i.load_model_wrapper(model)
    paths, conditions = protocol.source_data()
    indices = selected_indices()
    try:
        for dataset in protocol.DATASETS:
            path = feature_path(dataset, model)
            if os.path.exists(path):
                cached = torch.load(path, map_location="cpu", weights_only=False)
                if len(cached["flip"]) == N:
                    continue
            selected = indices[dataset]
            loader = DataLoader(protocol.ConditionalImages(
                [paths[dataset][index] for index in selected], conditions[dataset][selected], wrapper.transform),
                batch_size=1, num_workers=2, pin_memory=True)
            rows = []
            for batch_index, (images, _) in enumerate(loader):
                images = images.to(wrapper.device, non_blocking=True)
                original = wrapper.get_gt_idx(image_B3HW=images)["gt_idx_BL"]
                reconstruction = wrapper.get_ae_rec_and_quant_error(image_B3HW=images)
                reencoded = wrapper.get_gt_idx(image_B3HW=reconstruction["rec_B3HW"])["gt_idx_BL"]
                flip = token_flip_rate(original, reencoded)
                rows.append({"gt_idx": original.cpu(), "rec_idx": reencoded.cpu(), "flip": flip.cpu()})
                if (batch_index + 1) % 16 == 0 or batch_index + 1 == N:
                    print(f"{model}/{dataset}: {batch_index + 1}/{N}", flush=True)
            output = {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
            assert torch.isfinite(output["flip"]).all()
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
    bank = {method: [] for method in ("DAC", "reconstruction", "quantization", "PRADA")}
    for model in MODELS:
        scores = {method: [] for method in bank}
        for dataset in protocol.DATASETS:
            data = torch.load(feature_path(dataset, model), map_location="cpu", weights_only=False)
            features = torch.load(protocol.feature_path(dataset, model), map_location="cpu", weights_only=False)
            idx = indices[dataset]
            scores["DAC"].append(-data["flip"].numpy())
            scores["reconstruction"].append(features["rec_err"].numpy()[idx])
            scores["quantization"].append(features["quant_err"].float().numpy()[idx].mean(axis=1))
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
        "protocol": "strict LlamaGen exclusion; single-step token Hamming flip; negative bank-max flip and same-image continuous baselines",
        "GO": "bank DAC AUROC>=0.75; DAC-PRADA>=0.05 and DAC-reconstruction>=0.02 with both paired 95% CI lower>0",
    }, "per_model": per_model, "bank": {}, "comparisons": {}}
    for method, values in bank.items():
        result["bank"][method] = float(roc_auc_score(y, values))
    for baseline, offset in (("PRADA", 311000), ("reconstruction", 312000)):
        delta, interval = paired_boot_macro_fast(
            {"LlamaGen": (y, bank["DAC"], bank[baseline])}, n_boot=2000, seed=offset)
        result["comparisons"][f"DAC_minus_{baseline}"] = {"delta": delta, "CI95": interval}
    np.savez(os.path.join(OUT, "scores_bank.npz"), y=y, **bank)
    result["decision"] = {"GO": bool(
        result["bank"]["DAC"] >= 0.75
        and result["comparisons"]["DAC_minus_PRADA"]["delta"] >= 0.05
        and result["comparisons"]["DAC_minus_reconstruction"]["delta"] >= 0.02
        and result["comparisons"]["DAC_minus_PRADA"]["CI95"][0] > 0
        and result["comparisons"]["DAC_minus_reconstruction"]["CI95"][0] > 0)}
    with open(os.path.join(OUT, "discrete_attractor_p0.json"), "w") as f:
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
