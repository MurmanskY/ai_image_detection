"""DoU 官方发布权重在与 QS-ACDD 相同的未知家族、codec 和真实来源协议上评估。"""

import json
import os
import sys

import numpy as np
import torch
from torchvision.datasets import ImageFolder

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_official as dou  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import coverage_dropout_external_families as three  # noqa: E402
from analysis import dart_external_family_p0 as external  # noqa: E402
from analysis import qs_arf_seven_family as seven  # noqa: E402
from analysis import qs_codec_robustness as codec  # noqa: E402
from analysis import qs_external_real_v2 as v2  # noqa: E402
from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
GROUPS = ("main", "three", "seven", "codec", "v2")


def active_groups():
    return tuple(os.environ.get("DOU_GROUPS", ",".join(GROUPS)).split(","))


def paths_for(group):
    if group == "main":
        manifest = protocol.prepare()
        return {name: [os.path.join(PROJ, row["path"]) for row in manifest[name]]
                for name in protocol.DATASETS}
    if group == "three":
        paths = three.training_paths()
        return {name: paths[name] for name in ("ImageNet_real",) + three.TARGETS}
    if group == "seven":
        external.prepare_data()
        return {name: external.image_files(os.path.join(external.DATA_ROOT, name))
                for name in ("real",) + external.TARGETS}
    if group == "codec":
        output = {}
        for quality in codec.CODECS:
            manifest = json.load(open(os.path.join(codec.codec_root(quality), "manifest.json")))
            for name in protocol.DATASETS:
                output[f"jpeg{quality}_{name}"] = [os.path.join(PROJ, row["path"])
                                                   for row in manifest[name]]
        return output
    if group == "v2":
        external_real = v2.external_real
        external_real.prepare_subset()
        dataset = ImageFolder(external_real.SUBSET, allow_empty=True)
        return {"v2_real": [sample[0] for sample in dataset.samples]}
    raise ValueError(group)


def extract(groups):
    device_name = os.environ.get("DOU_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    model, transform = dou.build_model(device)
    batch_size = int(os.environ.get("DOU_BATCH", "32"))
    if os.environ.get("DOU_VERIFY", "0") == "1":
        verification_paths = paths_for("main")["arf_val_fake"][:2]
        report = dou.verify_direct_equivalence(model, verification_paths, transform, device)
        print(f"DoU direct/cache max error={report['max_error']:.3g}", flush=True)
    for group in groups:
        for dataset, paths in paths_for(group).items():
            dou.scores_or_extract(model, paths, transform, group, dataset, SEEDS, device, batch_size)


def evaluate_arrays(real, fake, cal_idx, test_idx, fake_idx, path):
    cal = real[cal_idx]
    real_test, fake_test = real[test_idx], fake[fake_idx]
    threshold = conformal_tau(cal)
    y = np.array([0] * len(real_test) + [1] * len(fake_test))
    scores = np.concatenate([real_test, fake_test])
    result = metric(y, scores, len(real_test), threshold)
    fp, fn = int((real_test > threshold).sum()), int((fake_test <= threshold).sum())
    result.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, len(real_test), z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake_test),
        "ACC@0.5": float((np.sum(real_test <= 0.5) + np.sum(fake_test > 0.5)) / len(scores)),
    })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, y=y, test=scores, cal=cal, threshold=threshold,
             external_cal_idx=cal_idx, external_test_idx=test_idx, external_fake_idx=fake_idx)
    return result


def summary(entries_by_seed):
    macro = [float(np.mean([entry["AUROC"] for entry in entries])) for entries in entries_by_seed]
    flat = [entry for entries in entries_by_seed for entry in entries]
    return {
        "AUROC_per_seed": macro, "mean": float(np.mean(macro)),
        "std": float(np.std(macro, ddof=1)),
        "FPR_range": [min(entry["FPR"] for entry in flat), max(entry["FPR"] for entry in flat)],
        "worst_FPR_one_sided_95_upper": max(entry["FPR_one_sided_95_upper"] for entry in flat),
        "TPR@0.1%FPR": float(np.mean([entry["TPR@0.1%FPR"] for entry in flat])),
        "TPR@1%FPR": float(np.mean([entry["TPR@1%FPR"] for entry in flat])),
        "TPR@5%FPR": float(np.mean([entry["TPR@5%FPR"] for entry in flat])),
        "ACC@0.5": float(np.mean([entry["ACC@0.5"] for entry in flat])),
    }


def paired(entries):
    delta, interval = paired_boot_macro_fast(entries, n_boot=2000, seed=171000)
    return {"DoU_minus_QS": delta, "CI95": interval}


def paired_by_seed(per_seed):
    rows = {}
    for seed, entries in per_seed.items():
        delta, interval = paired_boot_macro_fast(entries, n_boot=2000, seed=171000 + seed)
        rows[str(seed)] = {"DoU_minus_QS": delta, "CI95": interval}
    return rows


def evaluate(groups):
    results = {"config": {
        "seeds": SEEDS, "groups": groups,
        "model": "official DoU SD1.4 pretrained; no local target training",
        "sampling": "official per-layer VAE reparameterization; deterministic mu/logvar cached once",
        "protocol": "same saved images/splits/calibration as QS; probability scores; conformal threshold and official 0.5 ACC",
        "fairness": "DoU and QS have different training sources; paired CI is sample-level comparison, not equal-training-budget evidence",
        "example": True,
    }, "protocols": {}, "paired": {}, "summary": {}}
    if "main" in groups:
        entries, pair_seed = [], {}
        for seed in SEEDS:
            real = np.load(dou.score_path("main", "arf_val_real", seed))
            fake = np.load(dou.score_path("main", "arf_val_fake", seed))
            _, _, cal_idx, test_idx = protocol.external_split(seed)
            path = os.path.join(dou.OUT, "main", f"evaluation_seed{seed}.npz")
            entries.append([evaluate_arrays(real, fake, cal_idx, test_idx, np.arange(1000), path)])
            qs = np.load(sensitivity.score_path("alpha_0.05", seed))
            pair_seed[seed] = {"main": (qs["y"], np.load(path)["test"], qs["test"])}
        results["protocols"]["main"] = entries
        results["summary"]["main"] = summary(entries)
        results["paired"]["main"] = paired_by_seed(pair_seed)
    if "three" in groups:
        per_seed, pair_seed = [], {}
        for seed in SEEDS:
            real = np.load(dou.score_path("three", "ImageNet_real", seed))
            permutation = np.random.RandomState(7000 + seed).permutation(1000)
            cal_idx, test_idx = permutation[:500], permutation[500:]
            seed_entries, pair_entries = [], {}
            for target in three.TARGETS:
                fake = np.load(dou.score_path("three", target, seed))
                path = os.path.join(dou.OUT, "three", f"evaluation_{target}_seed{seed}.npz")
                seed_entries.append(evaluate_arrays(real, fake, cal_idx, test_idx, np.arange(300), path))
                qs = np.load(three.score_path(target, "fusion_quantile_gate", seed))
                pair_entries[target] = (qs["y"], np.load(path)["test"], qs["test"])
            per_seed.append(seed_entries)
            pair_seed[seed] = pair_entries
        results["protocols"]["three"] = per_seed
        results["summary"]["three"] = summary(per_seed)
        results["paired"]["three"] = paired_by_seed(pair_seed)
    if "seven" in groups:
        per_seed, pair_seed = [], {}
        for seed in SEEDS:
            real = np.load(dou.score_path("seven", "real", seed))
            _, _, cal_idx, test_idx, _, _, fake_test = external.fixed_splits(seed)
            seed_entries, pair_entries = [], {}
            for target in external.TARGETS:
                fake = np.load(dou.score_path("seven", target, seed))
                path = os.path.join(dou.OUT, "seven", f"evaluation_{target}_seed{seed}.npz")
                seed_entries.append(evaluate_arrays(real, fake, cal_idx, test_idx, fake_test, path))
                qs = np.load(seven.score_path(target, "fusion_quantile_gate", seed))
                pair_entries[target] = (qs["y"], np.load(path)["test"], qs["test"])
            per_seed.append(seed_entries)
            pair_seed[seed] = pair_entries
        results["protocols"]["seven"] = per_seed
        results["summary"]["seven"] = summary(per_seed)
        results["paired"]["seven"] = paired_by_seed(pair_seed)
    if "codec" in groups:
        for quality in ("original",) + codec.CODECS:
            label = quality if quality == "original" else f"jpeg{quality}"
            calibrations = ("original",) if quality == "original" else ("original", "codec")
            for calibration in calibrations:
                entries, pair_seed = [], {}
                for seed in SEEDS:
                    if quality == "original":
                        real = np.load(dou.score_path("main", "arf_val_real", seed))[:codec.N_REAL]
                        fake = np.load(dou.score_path("main", "arf_val_fake", seed))[:codec.N_FAKE]
                    else:
                        real = np.load(dou.score_path("codec", f"{label}_arf_val_real", seed))
                        fake = np.load(dou.score_path("codec", f"{label}_arf_val_fake", seed))
                    permutation = np.random.RandomState(9000 + seed).permutation(codec.N_REAL)
                    cal_idx, test_idx = permutation[:500], permutation[500:]
                    if calibration == "original":
                        original = np.load(dou.score_path("main", "arf_val_real", seed))[:codec.N_REAL]
                        cal_real = original[cal_idx]
                    else:
                        cal_real = real[cal_idx]
                    real_test, fake_test = real[test_idx], fake[np.arange(codec.N_FAKE)]
                    threshold = conformal_tau(cal_real)
                    y = np.array([0] * len(real_test) + [1] * len(fake_test))
                    scores = np.concatenate([real_test, fake_test])
                    result = metric(y, scores, len(real_test), threshold)
                    fp, fn = int((real_test > threshold).sum()), int((fake_test <= threshold).sum())
                    result.update({"FPR_one_sided_95_upper": wilson_interval(
                        fp, len(real_test), z=1.6448536269514722)[1],
                        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake_test),
                        "ACC@0.5": float((np.sum(real_test <= 0.5) + np.sum(fake_test > 0.5)) / len(scores))})
                    path = os.path.join(dou.OUT, "codec", f"evaluation_{label}_{calibration}_seed{seed}.npz")
                    np.savez(path, y=y, test=scores, cal=cal_real, threshold=threshold,
                             external_cal_idx=cal_idx, external_test_idx=test_idx)
                    entries.append([result])
                    qs = np.load(os.path.join(codec.OUT, f"scores_{label}_quantile_{calibration}_seed{seed}.npz"))
                    pair_seed[seed] = {label: (qs["y"], scores, qs["test"])}
                name = f"codec_{label}_{calibration}"
                results["protocols"][name] = entries
                results["summary"][name] = summary(entries)
                results["paired"][name] = paired_by_seed(pair_seed)
    if "v2" in groups:
        for calibration in ("original", "v2"):
            entries, pair_seed = [], {}
            for seed in SEEDS:
                real = np.load(dou.score_path("v2", "v2_real", seed))
                fake = np.load(dou.score_path("main", "arf_val_fake", seed))
                if calibration == "original":
                    original = np.load(dou.score_path("main", "arf_val_real", seed))
                    cal_idx = protocol.external_split(seed)[2]
                    cal = original[cal_idx]
                    test_idx = np.arange(300)
                else:
                    permutation = np.random.RandomState(11000 + seed).permutation(300)
                    cal_idx, test_idx = permutation[:150], permutation[150:]
                    cal = real[cal_idx]
                real_test = real[test_idx]
                threshold = conformal_tau(cal)
                y = np.array([0] * len(real_test) + [1] * len(fake))
                scores = np.concatenate([real_test, fake])
                result = metric(y, scores, len(real_test), threshold)
                fp, fn = int((real_test > threshold).sum()), int((fake <= threshold).sum())
                result.update({"FPR_one_sided_95_upper": wilson_interval(
                    fp, len(real_test), z=1.6448536269514722)[1],
                    "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
                    "ACC@0.5": float((np.sum(real_test <= 0.5) + np.sum(fake > 0.5)) / len(scores))})
                path = os.path.join(dou.OUT, "v2", f"evaluation_{calibration}_seed{seed}.npz")
                np.savez(path, y=y, test=scores, cal=cal, threshold=threshold,
                         external_cal_idx=cal_idx, external_test_idx=test_idx)
                entries.append([result])
                qs = np.load(v2.score_path("quantile", calibration, seed))
                pair_seed[seed] = {"v2": (qs["y"], scores, qs["test"])}
            name = f"v2_{calibration}"
            results["protocols"][name] = entries
            results["summary"][name] = summary(entries)
            results["paired"][name] = paired_by_seed(pair_seed)
    with open(os.path.join(dou.OUT, "dou_same_protocol.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def main():
    os.makedirs(dou.OUT, exist_ok=True)
    groups = active_groups()
    if any(group not in GROUPS for group in groups):
        raise ValueError(groups)
    stage = os.environ.get("DOU_STAGE", "all")
    if stage in ("features", "all"):
        extract(groups)
    if stage in ("evaluate", "all"):
        evaluate(groups)


if __name__ == "__main__":
    main()
