"""D³QE 非目标训练后在统一无损 PNG 上的三家族评估。"""

import gc
import json
import os
import sys

import numpy as np
import torch
from torchvision import transforms as T

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis import d3qe_unknown_families as d3qe  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402

OUT = os.path.join(fc.OUT, "d3qe")


def score_path(case, seed):
    return os.path.join(OUT, f"scores_{case}_seed{seed}.npz")


def evaluate_target(metadata):
    target, seed = metadata["case"], metadata["seed"]
    ref_idx, select_idx, _, _, _, _, _ = d3qe.experiment.conditions.c2i.fixed_test_split(seed)
    train_idx, val_idx, _ = d3qe.experiment.conditions.c2i.fake_split(seed)
    paths = d3qe.experiment.training_paths()
    transform = T.Compose([
        T.RandomResizedCrop(256, scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
        T.ToTensor(), T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    eval_transform = T.Compose([
        T.Resize(256), T.CenterCrop(256), T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    train_paths = [paths["ImageNet_real"][i] for i in ref_idx]
    train_labels = [0] * len(ref_idx)
    val_paths = [paths["ImageNet_real"][i] for i in select_idx]
    val_labels = [0] * len(select_idx)
    for generator in d3qe.TRAIN_BY_TARGET[target]:
        train_paths.extend(paths[generator][i] for i in train_idx)
        train_labels.extend([1] * len(train_idx))
        val_paths.extend(paths[generator][i] for i in val_idx)
        val_labels.extend([1] * len(val_idx))
    model = d3qe.build_model()
    model, best_ap = d3qe.train_model(
        model, d3qe.LabeledImages(train_paths, train_labels, transform),
        d3qe.LabeledImages(val_paths, val_labels, eval_transform), seed)
    manifest = json.load(open(os.path.join(fc.case_root(target, seed), "manifest.json")))
    rows = manifest["images"]
    real_paths = [row["path"] for row in rows if row["role"] == "real"]
    fake_paths = [row["path"] for row in rows if row["role"] == "fake"]
    real = d3qe.predict(model, d3qe.LabeledImages(real_paths, [0] * len(real_paths), eval_transform))
    fake = d3qe.predict(model, d3qe.LabeledImages(fake_paths, [1] * len(fake_paths), eval_transform))
    n_cal = metadata["n_cal"]
    cal, real_test = real[:n_cal], real[n_cal:]
    threshold = conformal_tau(cal)
    y = np.array([0] * len(real_test) + [1] * len(fake))
    scores = np.concatenate([real_test, fake])
    result = metric(y, scores, len(real_test), threshold)
    fp, fn = int((real_test > threshold).sum()), int((fake <= threshold).sum())
    result.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, len(real_test), z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
        "ACC@0.5": float((np.sum(real_test <= 0.5) + np.sum(fake > 0.5)) / len(scores)),
        "validation_AP": best_ap,
    })
    os.makedirs(OUT, exist_ok=True)
    np.savez(score_path(target, seed), y=y, test=scores, cal=cal, threshold=threshold)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def summarize(results):
    output = {}
    for case in results["cases"]:
        entries = [results["cases"][case][str(seed)] for seed in fc.iapl.SEEDS]
        aucs = [entry["AUROC"] for entry in entries]
        output[case] = {"AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
                        "std": float(np.std(aucs, ddof=1)),
                        "FPR_range": [min(entry["FPR"] for entry in entries),
                                      max(entry["FPR"] for entry in entries)],
                        "TPR@1%FPR": float(np.mean([entry["TPR@1%FPR"] for entry in entries])),
                        "TPR@5%FPR": float(np.mean([entry["TPR@5%FPR"] for entry in entries])),
                        "ACC@0.5": float(np.mean([entry["ACC@0.5"] for entry in entries]))}
    return output


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {"config": {"seeds": fc.iapl.SEEDS, "targets": d3qe.TARGETS,
                          "protocol": "same original non-target training as strict D3QE; lossless PNG target evaluation",
                          "example": True}, "cases": {}}
    for seed in fc.iapl.SEEDS:
        for metadata in fc.cases(seed):
            if metadata["group"] != "three":
                continue
            target = metadata["case"]
            if os.path.exists(score_path(target, seed)):
                continue
            result = evaluate_target(metadata)
            results["cases"].setdefault(target, {})[str(seed)] = result
            print(f"format-control D3QE {target} seed={seed} AUROC={result['AUROC']:.4f}", flush=True)
            with open(os.path.join(OUT, "format_control_d3qe_partial.json"), "w") as f:
                json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "format_control_d3qe.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
