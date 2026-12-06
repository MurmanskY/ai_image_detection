"""Data Provenance 原 encoder 在统一无损 PNG 上的跨参考模型评估。"""

import gc
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis import dataprov_unknown_families as dp  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402

OUT = os.path.join(fc.OUT, "dataprov")


def custom_bank_scores(caches, values, bank, ref_idx, signal):
    scores = []
    for model in bank:
        family = dp.MODEL_FAMILY[model]
        reference = caches[family][f"{signal}::ImageNet_real"][ref_idx]
        center, scale = reference.mean(), reference.std() + 1e-6
        scores.append((values - center) / scale)
    return np.max(np.stack(scores, axis=1), axis=1)


def score_path(case, method, seed):
    return os.path.join(OUT, f"scores_{case}_{method}_seed{seed}.npz")


def main():
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = {"config": {"seeds": fc.iapl.SEEDS, "signals": dp.SIGNALS,
                          "protocol": "original encoders; per-model original real-reference z-normalization; non-target bank max; lossless PNG",
                          "var_quantization": "original greedy, not optimized token search", "example": True},
               "cases": {}}
    for family in dp.FAMILIES:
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
        model = build_model(family, cfg, device=device)
        model.eval()
        caches = {name: np.load(dp.cache_path(name)) for name in dp.FAMILIES}
        for seed in fc.iapl.SEEDS:
            ref_idx, _, _, _, _, _, _ = dp.experiment.conditions.c2i.fixed_test_split(seed)
            for metadata in fc.cases(seed):
                case = metadata["case"]
                if metadata["group"] != "three" or family not in [dp.MODEL_FAMILY[m] for m in metadata["bank"]]:
                    continue
                manifest = json.load(open(os.path.join(fc.case_root(case, seed), "manifest.json")))
                rows = manifest["images"]
                values = {}
                for role in ("real", "fake"):
                    paths = [row["path"] for row in rows if row["role"] == role]
                    loader = DataLoader(dp.experiment.univfd.Images(paths, model.image_transform()),
                                        batch_size=8, num_workers=4, pin_memory=True)
                    signals_values = {}
                    with torch.inference_mode():
                        for images in loader:
                            native = model.to_model_range(images.to(device))
                            output = signals.provenance_signals(model, native)
                            for key, value in output.items():
                                signals_values.setdefault(key, []).append(-value)
                    for key, value in signals_values.items():
                        values[f"{key}::{role}"] = np.concatenate(value)
                for method in dp.SIGNALS:
                    cal = custom_bank_scores(caches, values[f"{method}::real"], metadata["bank"], ref_idx, method)[:metadata["n_cal"]]
                    real_all = custom_bank_scores(caches, values[f"{method}::real"], metadata["bank"], ref_idx, method)
                    real = real_all[metadata["n_cal"]:]
                    fake = custom_bank_scores(caches, values[f"{method}::fake"], metadata["bank"], ref_idx, method)
                    threshold = conformal_tau(cal)
                    y = np.array([0] * len(real) + [1] * len(fake))
                    scores = np.concatenate([real, fake])
                    result = metric(y, scores, len(real), threshold)
                    fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
                    result.update({"FPR_one_sided_95_upper": wilson_interval(
                        fp, len(real), z=1.6448536269514722)[1], "false_negatives": fn,
                        "TPR_at_external_threshold": 1 - fn / len(fake),
                        "ACC@0.5": float((np.sum(real <= 0.5) + np.sum(fake > 0.5)) / len(scores))})
                    results["cases"].setdefault(case, {}).setdefault(str(seed), {})[method] = result
                    np.savez(score_path(case, method, seed), y=y, test=scores, cal=cal, threshold=threshold)
                print(f"format-control DP {family} {case} seed={seed} complete", flush=True)
                with open(os.path.join(OUT, "format_control_dataprov_partial.json"), "w") as f:
                    json.dump(results, f, indent=2)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary = {}
    for case in results["cases"]:
        for method in dp.SIGNALS:
            entries = [results["cases"][case][str(seed)][method] for seed in fc.iapl.SEEDS]
            aucs = [entry["AUROC"] for entry in entries]
            summary[f"{case}::{method}"] = {
                "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
                "std": float(np.std(aucs, ddof=1)),
                "FPR_range": [min(entry["FPR"] for entry in entries), max(entry["FPR"] for entry in entries)],
                "TPR@1%FPR": float(np.mean([entry["TPR@1%FPR"] for entry in entries])),
                "TPR@5%FPR": float(np.mean([entry["TPR@5%FPR"] for entry in entries])),
                "ACC@0.5": float(np.mean([entry["ACC@0.5"] for entry in entries])),
            }
    results["summary"] = summary
    with open(os.path.join(OUT, "format_control_dataprov.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
