"""Data Provenance 原始 encoder 的跨参考模型未知家族评估。"""

import gc
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_external_families as experiment  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "dataprov_unknown_families")
SEEDS = experiment.SEEDS
TARGETS = experiment.TARGETS
TARGET_FAMILY = {"LlamaGen_fake": "llamagen", "RAR_fake": "rar", "VAR_fake": "var"}
FAMILIES = ("llamagen", "var", "rar")
MODEL_FAMILY = {
    "llamagen_b256": "llamagen", "llamagen_l256": "llamagen",
    "var_d20": "var", "var_d30": "var", "rar_l": "rar",
}
SIGNALS = ("reconstruction", "quant_loss", "enc_loss",
           "enc_loss_uncalibrated", "combined")


def acquire_gpu():
    if "DART_DP_GPU" in os.environ:
        os.environ["DART_P3_GPU"] = os.environ["DART_DP_GPU"]
        experiment.base.acquire_gpu()
    else:
        experiment.protocol.c2i.acquire_gpu()


def cache_path(family):
    return os.path.join(OUT, f"scores_{family}.npz")


@torch.inference_mode()
def extract_family(family):
    acquire_gpu()
    sys.path.insert(0, os.path.join(PROJ, "third_party", "DataProvenanceIAR"))
    from dataprov import build_model, signals
    from dataprov.config import load_config

    overrides = ["load_generator=false"]
    if family == "var":
        overrides += ["token_optim=false",
                      f"vae_path={os.path.join(PROJ, 'third_party', 'DataProvenanceIAR', 'checkpoints', 'var', 'vae_ch160v4096z32.pth')}"]
    elif family == "llamagen":
        overrides.append(f"vq_path={os.path.join(PROJ, 'pretrained', 'vq_ds16_c2i.pt')}")
    cfg = load_config(family, overrides)
    model = build_model(family, cfg, device="cuda:0")
    model.eval()
    paths = experiment.training_paths()
    output = dict(np.load(cache_path(family))) if os.path.exists(cache_path(family)) else {}
    datasets = ("ImageNet_real",) + TARGETS + tuple(dict.fromkeys(
        gen for gens in experiment.TRAIN_BY_TARGET.values() for gen in gens))
    for dataset in datasets:
        if f"enc_loss::{dataset}" in output:
            continue
        loader = DataLoader(experiment.univfd.Images(paths[dataset], model.image_transform()),
                            batch_size=8, num_workers=4, pin_memory=True)
        values = {}
        for images in loader:
            native = model.to_model_range(images.cuda(non_blocking=True))
            scores = signals.provenance_signals(model, native)
            for key, value in scores.items():
                values.setdefault(key, []).append(-value)
        for key, value in values.items():
            output[f"{key}::{dataset}"] = np.concatenate(value)
        print(f"DataProvenance {family} {dataset} complete", flush=True)
    np.savez(cache_path(family), **output)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def score_path(bank_mode, target, method, seed):
    return os.path.join(OUT, f"scores_{bank_mode}_{target}_{method}_seed{seed}.npz")


def bank_scores(caches, bank, dataset, indices, ref_idx, signal):
    model_scores = []
    for model in bank:
        values = caches[MODEL_FAMILY[model]][f"{signal}::{dataset}"]
        reference = caches[MODEL_FAMILY[model]][f"{signal}::ImageNet_real"][ref_idx]
        center = reference.mean()
        scale = reference.std() + 1e-6
        model_scores.append((values[indices] - center) / scale)
    return np.max(np.stack(model_scores, axis=1), axis=1)


def summarize(results):
    summary = {}
    for bank_mode in ("bank_excluded", "target_family_available"):
        bank_summary = {}
        for method in SIGNALS:
            macro, fprs, uppers = [], [], []
            tprs = {level: [] for level in ("0.1", "1", "5")}
            per_target = {target: [] for target in TARGETS}
            for seed in SEEDS:
                entries = [results["seeds"][str(seed)][bank_mode][target][method]
                           for target in TARGETS]
                macro.append(float(np.mean([entry["AUROC"] for entry in entries])))
                for target, entry in zip(TARGETS, entries):
                    per_target[target].append(entry["AUROC"])
                fprs.extend(entry["FPR"] for entry in entries)
                uppers.extend(entry["FPR_one_sided_95_upper"] for entry in entries)
                for level in tprs:
                    tprs[level].extend(entry[f"TPR@{level}%FPR"] for entry in entries)
            bank_summary[method] = {
                "macro_AUROC_per_seed": macro, "mean": float(np.mean(macro)),
                "std": float(np.std(macro, ddof=1)),
                "per_target_mean_AUROC": {target: float(np.mean(values))
                                          for target, values in per_target.items()},
                "FPR_range": [min(fprs), max(fprs)], "worst_FPR_one_sided_95_upper": max(uppers),
                **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
            }
        summary[bank_mode] = bank_summary
    return summary


def evaluate():
    caches = {family: np.load(cache_path(family)) for family in FAMILIES}
    results = {"config": {
        "seeds": SEEDS, "signals": SIGNALS, "model_family": MODEL_FAMILY,
        "protocol": "original encoder; per-model real-reference z-normalization and bank Max; target-family exclusion vs target-family-only",
        "var_quantization": "original greedy, not official optimized token search",
        "score_direction": "negative official signals, higher means fake",
        "example": True,
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, _, _, _, _, _ = experiment.conditions.c2i.fixed_test_split(seed)
        permutation = np.random.RandomState(7000 + seed).permutation(1000)
        cal_idx, test_idx = permutation[:500], permutation[500:]
        seed_result = {"bank_excluded": {}, "target_family_available": {}}
        for bank_mode in ("bank_excluded", "target_family_available"):
            for target in TARGETS:
                if bank_mode == "bank_excluded":
                    bank = experiment.base.BANKS[target]
                else:
                    family = TARGET_FAMILY[target]
                    bank = tuple(model for model in MODEL_FAMILY if MODEL_FAMILY[model] == family)
                target_result = {}
                for method in SIGNALS:
                    cal = bank_scores(caches, bank, "ImageNet_real", cal_idx, ref_idx, method)
                    real = bank_scores(caches, bank, "ImageNet_real", test_idx, ref_idx, method)
                    fake = bank_scores(caches, bank, target, np.arange(300), ref_idx, method)
                    tau = conformal_tau(cal)
                    y = np.array([0] * len(real) + [1] * len(fake))
                    scores = np.concatenate([real, fake])
                    target_result[method] = metric(y, scores, len(real), tau)
                    fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                    target_result[method].update({
                        "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
                    })
                    np.savez(score_path(bank_mode, target, method, seed),
                             y=y, test=scores, cal=cal, threshold=tau, models=np.array(bank),
                             external_cal_idx=cal_idx, external_test_idx=test_idx)
                seed_result[bank_mode][target] = target_result
                print(f"DP seed={seed} {bank_mode} target={target} "
                      f"combined={target_result['combined']['AUROC']:.4f}", flush=True)
        results["seeds"][str(seed)] = seed_result
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "dataprov_unknown_families.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    stage = os.environ.get("DART_DP_STAGE", "evaluate")
    if stage == "features":
        families = tuple(os.environ.get("DART_DP_FAMILIES", ",".join(FAMILIES)).split(","))
        for family in families:
            extract_family(family)
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
