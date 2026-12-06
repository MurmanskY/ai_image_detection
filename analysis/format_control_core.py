"""DoU/IAPL 在统一无损 PNG 上的同图评估与配对比较。"""

import json
import os
import sys

import numpy as np
import torch

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis import dou_official as dou  # noqa: E402
from analysis import iapl_same_protocol as iapl  # noqa: E402
from analysis import dou_iapl_paired as paired  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(fc.OUT, os.environ.get("FORMAT_RUN_NAME", "core"))
METHODS = ("dou", "iapl")


def metric_path(method, case, seed):
    return os.path.join(OUT, "evaluations", f"{method}_{case}_seed{seed}.npz")


def original_scores(case, seed, method):
    n_cal, n_real, n_fake = 0, 0, 0
    spec = next(spec for spec in iapl.specs([group for group in ("main", "three", "seven")
                                            if group != "codec" and group != "v2"], seed)
                if spec[0] == case)
    _, _, cal_idx, test_idx, fake_idx, _, n_cal, n_real, n_fake = spec
    positions = iapl.subset_positions(case, seed, (n_cal, n_real, n_fake),
                                      (len(cal_idx), len(test_idx), len(fake_idx)))
    if method == "dou":
        return iapl.qs_subset(paired.dou_path(case, seed), *positions), positions
    path = os.path.join(iapl.OUT, "evaluations", f"{method}_{case}_seed{seed}.npz")
    saved = np.load(path)
    return (saved["cal"], saved["test"][:n_real], saved["test"][n_real:]), positions


def evaluate_case(metadata, model, transform, device, methods):
    case, seed = metadata["case"], metadata["seed"]
    manifest = json.load(open(os.path.join(fc.case_root(case, seed), "manifest.json")))
    rows = manifest["images"]
    real_rows = [row for row in rows if row["role"] == "real"]
    fake_rows = [row for row in rows if row["role"] == "fake"]
    real_paths = [row["path"] for row in real_rows]
    fake_paths = [row["path"] for row in fake_rows]
    n_cal, n_real, n_fake = metadata["n_cal"], metadata["n_real"], metadata["n_fake"]
    output = {}
    if "dou" in methods:
        dou.scores_or_extract(model, real_paths, transform, "format_control", f"{case}_seed{seed}_real", (0, 1, 2), device)
        dou.scores_or_extract(model, fake_paths, transform, "format_control", f"{case}_seed{seed}_fake", (0, 1, 2), device)
        real_all = np.load(dou.score_path("format_control", f"{case}_seed{seed}_real", seed))
        fake_all = np.load(dou.score_path("format_control", f"{case}_seed{seed}_fake", seed))
        cal, real, fake = real_all[:n_cal], real_all[n_cal:], fake_all
        output["dou"] = iapl.metric_arrays(cal, real, fake, metric_path("dou", case, seed))
    if "iapl" in methods:
        iapl.OUT = os.path.join(fc.OUT, "iapl")
        real_all, _ = iapl.predict_paths(real_paths, model, transform, device, seed)
        fake_all, _ = iapl.predict_paths(fake_paths, model, transform, device, seed)
        cal, real, fake = real_all[:n_cal], real_all[n_cal:], fake_all
        output["iapl"] = iapl.metric_arrays(cal, real, fake, metric_path("iapl", case, seed))
    return output


def summarize(results):
    output = {}
    for case in results["cases"]:
        methods = results["cases"][case][str(iapl.SEEDS[0])].keys()
        for method in methods:
            entries = [results["cases"][case][str(seed)][method] for seed in iapl.SEEDS]
            aucs = [entry["AUROC"] for entry in entries]
            output[f"{case}::{method}"] = {
                "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
                "std": float(np.std(aucs, ddof=1)),
                "FPR_range": [min(entry["FPR"] for entry in entries),
                              max(entry["FPR"] for entry in entries)],
                "TPR@1%FPR": float(np.mean([entry["TPR@1%FPR"] for entry in entries])),
                "TPR@5%FPR": float(np.mean([entry["TPR@5%FPR"] for entry in entries])),
                "ACC@0.5": float(np.mean([entry["ACC@0.5"] for entry in entries])),
            }
    return output


def paired_tests(results):
    output = {}
    if not all(method in results["cases"][next(iter(results["cases"]))][str(iapl.SEEDS[0])]
               for method in METHODS):
        return output
    for case in results["cases"]:
        rows = {}
        for seed in iapl.SEEDS:
            dou_scores = np.load(metric_path("dou", case, seed))["test"]
            iapl_scores = np.load(metric_path("iapl", case, seed))["test"]
            y = np.load(metric_path("dou", case, seed))["y"]
            delta, interval = paired_boot_macro_fast({case: (y, iapl_scores, dou_scores)},
                                                    n_boot=2000, seed=201000 + seed)
            rows[str(seed)] = {"IAPL_minus_DoU": delta, "CI95": interval}
        output[case] = rows
    return output


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = tuple(os.environ.get("FORMAT_GROUPS", ",".join(fc.GROUPS)).split(","))
    methods = tuple(os.environ.get("FORMAT_METHODS", ",".join(METHODS)).split(","))
    device = torch.device(os.environ.get("FORMAT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    if "dou" in methods:
        model, transform = dou.build_model(device)
    else:
        method = iapl.IAPL({"checkpoint": "pretrained/IAPL/checkpoint_best_acc_sd14.pth",
                            "clip_path": "pretrained/clip/ViT-L-14.pt"})
        transform = method.get_transform(False)
        model = method.build_model().to(device)
    results = {"config": {"seeds": iapl.SEEDS, "groups": groups, "methods": methods,
                          "protocol": "lossless PNG for both classes; identical pixels and random subsets; three seeds",
                          "example": True}, "cases": {}}
    for seed in iapl.SEEDS:
        for metadata in fc.cases(seed):
            if metadata["group"] not in groups:
                continue
            case = metadata["case"]
            evaluated = evaluate_case(metadata, model, transform, device, methods)
            results["cases"].setdefault(case, {})[str(seed)] = evaluated
            print(f"format-control {case} seed={seed}: " + "; ".join(
                f"{method}={entry['AUROC']:.4f}" for method, entry in evaluated.items()), flush=True)
            with open(os.path.join(OUT, "format_control_core_partial.json"), "w") as f:
                json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired"] = paired_tests(results)
    with open(os.path.join(OUT, "format_control_core.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
