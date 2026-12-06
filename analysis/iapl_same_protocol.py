"""IAPL 官方 TTA 的三 seed 子样本跨协议评估，与 QS 在相同子集上配对。"""

import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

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
from baselines.iapl import IAPL  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "iapl_official_random")
SEEDS = (0, 1, 2)
GROUPS = ("main", "three", "seven", "codec", "v2")


class Views(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from PIL import Image
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def raw_path(paths, seed):
    digest = hashlib.sha256((str(seed) + "\n" + "\n".join(paths)).encode()).hexdigest()[:24]
    return os.path.join(OUT, "raw", f"{digest}.npz")


def predict_paths(paths, model, transform, device, seed):
    path = raw_path(paths, seed)
    if os.path.exists(path):
        saved = np.load(path)
        assert saved["paths"].tolist() == list(paths)
        return saved["scores"], float(saved["seconds"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    loader = DataLoader(Views(paths, transform), batch_size=1, shuffle=False, num_workers=0)
    scores = []
    start = time.perf_counter()
    for images in loader:
        with torch.no_grad():
            score = model(images.to(device)).float().cpu().numpy()
        scores.append(score)
    seconds = time.perf_counter() - start
    output = np.concatenate(scores)
    assert len(output) == len(paths) and np.isfinite(output).all()
    np.savez(path + ".tmp", scores=output, paths=np.asarray(paths), seconds=seconds)
    os.replace(path + ".tmp.npz", path)
    print(f"IAPL {len(paths)} images seed={seed} {seconds:.1f}s", flush=True)
    return output, seconds


def metric_arrays(cal, real, fake, path):
    threshold = conformal_tau(cal)
    y = np.array([0] * len(real) + [1] * len(fake))
    scores = np.concatenate([real, fake])
    result = metric(y, scores, len(real), threshold)
    fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
    result.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
        "ACC@0.5": float((np.sum(real <= 0.5) + np.sum(fake > 0.5)) / len(scores)),
    })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, y=y, test=scores, cal=cal, threshold=threshold)
    return result


def subset_positions(case, seed, counts, lengths):
    digest = hashlib.sha256(case.encode()).digest()
    case_seed = int.from_bytes(digest[:4], "little")
    rng = np.random.RandomState(case_seed ^ (seed + 1))
    return tuple(np.sort(rng.choice(length, count, replace=False))
                 for count, length in zip(counts, lengths))


def qs_subset(path, cal_pos, test_pos, fake_pos):
    saved = np.load(path)
    full_real = int((saved["y"] == 0).sum())
    return (saved["cal"][cal_pos], saved["test"][:full_real][test_pos],
            saved["test"][full_real:][fake_pos])


def summary(per_seed):
    macro = [float(np.mean([entry["AUROC"] for entry in entries])) for entries in per_seed]
    flat = [entry for entries in per_seed for entry in entries]
    return {"AUROC_per_seed": macro, "mean": float(np.mean(macro)),
            "std": float(np.std(macro, ddof=1)),
            "FPR_range": [min(x["FPR"] for x in flat), max(x["FPR"] for x in flat)],
            "TPR@1%FPR": float(np.mean([x["TPR@1%FPR"] for x in flat])),
            "TPR@5%FPR": float(np.mean([x["TPR@5%FPR"] for x in flat])),
            "ACC@0.5": float(np.mean([x["ACC@0.5"] for x in flat]))}


def case_spec(group, seed):
    main_manifest = protocol.prepare()
    main_paths = {name: [os.path.join(PROJ, row["path"]) for row in main_manifest[name]]
                  for name in protocol.DATASETS}
    if group == "main":
        _, _, cal, test = protocol.external_split(seed)
        return [("main", main_paths["arf_val_real"], cal, test,
                 main_paths["arf_val_fake"], np.arange(1000),
                 sensitivity.score_path("alpha_0.05", seed), 300, 200, 200)]
    if group == "three":
        paths = three.training_paths()
        permutation = np.random.RandomState(7000 + seed).permutation(1000)
        cal, test = permutation[:500], permutation[500:]
        return [(target, paths["ImageNet_real"], cal, test, paths[target], np.arange(300),
                 three.score_path(target, "fusion_quantile_gate", seed), 150, 150, 100)
                for target in three.TARGETS]
    if group == "seven":
        _, _, cal, test, _, _, fake_test = external.fixed_splits(seed)
        return [(target, external.image_files(os.path.join(external.DATA_ROOT, "real")),
                 cal, test, external.image_files(os.path.join(external.DATA_ROOT, target)), fake_test,
                 seven.score_path(target, "fusion_quantile_gate", seed), 100, 100, 50)
                for target in external.TARGETS]
    if group == "v2":
        dataset = ImageFolder(v2.external_real.SUBSET, allow_empty=True)
        v2_paths = [sample[0] for sample in dataset.samples]
        permutation = np.random.RandomState(11000 + seed).permutation(300)
        _, _, original_cal, _ = protocol.external_split(seed)
        return [("v2_original", main_paths["arf_val_real"] + v2_paths, original_cal,
                 len(main_paths["arf_val_real"]) + np.arange(300),
                 main_paths["arf_val_fake"], np.arange(1000),
                 v2.score_path("quantile", "original", seed), 300, 150, 150),
                ("v2_v2", v2_paths, permutation[:150], permutation[150:],
                 main_paths["arf_val_fake"], np.arange(1000),
                 v2.score_path("quantile", "v2", seed), 75, 75, 150)]
    raise ValueError(group)


def codec_specs(seed):
    main_manifest = protocol.prepare()
    main_real = [os.path.join(PROJ, row["path"]) for row in main_manifest["arf_val_real"]]
    main_fake = [os.path.join(PROJ, row["path"]) for row in main_manifest["arf_val_fake"]]
    output = []
    for quality in ("original",) + codec.CODECS:
        label = quality if quality == "original" else f"jpeg{quality}"
        if quality == "original":
            real, fake = main_real[:1000], main_fake[:300]
        else:
            manifest = json.load(open(os.path.join(codec.codec_root(quality), "manifest.json")))
            real = [os.path.join(PROJ, row["path"]) for row in manifest["arf_val_real"]]
            fake = [os.path.join(PROJ, row["path"]) for row in manifest["arf_val_fake"]]
        permutation = np.random.RandomState(9000 + seed).permutation(1000)
        cal, test = permutation[:500], permutation[500:]
        calibrations = ("original",) if quality == "original" else ("original", "codec")
        for calibration in calibrations:
            if calibration == "original" and quality != "original":
                real_paths = main_real[:1000] + real
                test_idx = 1000 + test
            else:
                real_paths, test_idx = real, test
            output.append((f"codec_{label}_{calibration}", real_paths, cal, test_idx,
                           fake, np.arange(300),
                           os.path.join(codec.OUT, f"scores_{label}_quantile_{calibration}_seed{seed}.npz"),
                           200, 200, 100))
    return output


def specs(groups, seed):
    output = []
    for group in groups:
        output.extend(codec_specs(seed) if group == "codec" else case_spec(group, seed))
    return output


def run(groups):
    os.makedirs(OUT, exist_ok=True)
    device = torch.device(os.environ.get("IAPL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    method = IAPL({"checkpoint": "pretrained/IAPL/checkpoint_best_acc_sd14.pth",
                   "clip_path": "pretrained/clip/ViT-L-14.pt"})
    transform = method.get_transform(False)
    model = method.build_model().to(device)
    results = {"config": {
        "seeds": SEEDS, "groups": groups, "protocol": "official IAPL SD1.4 TTA; deterministic uniform-random subsets; exact same QS images and recalibration",
        "sizes": {"main": [300, 200, 200], "three": [150, 150, 100],
                  "seven": [100, 100, 50], "codec": [200, 200, 100],
                  "v2_original": [300, 150, 150], "v2_v2": [75, 75, 150]},
        "example": True, "example_scope": "uniform-random-subset-3seed; not comparable to full-dataset point estimates",
        "training_sources_note": "IAPL and QS use different training sources; paired comparisons are sample-level only",
    }, "protocols": {}, "paired": {}, "summary": {}, "timings": {}}
    for name in sorted({spec[0] for seed in SEEDS for spec in specs(groups, seed)}):
        per_seed, pair_seed, times = [], {}, []
        for seed in SEEDS:
            entries, pair_entries = [], {}
            for case, real_paths, cal_idx, test_idx, fake_paths, fake_idx, qs_path, n_cal, n_real, n_fake in specs(groups, seed):
                if case != name:
                    continue
                cal_pos, test_pos, fake_pos = subset_positions(
                    case, seed, (n_cal, n_real, n_fake),
                    (len(cal_idx), len(test_idx), len(fake_idx)))
                cal_idx, test_idx, fake_idx = cal_idx[cal_pos], test_idx[test_pos], fake_idx[fake_pos]
                real_paths, fake_paths = np.asarray(real_paths), np.asarray(fake_paths)
                path = os.path.join(OUT, "evaluations", f"{case}_seed{seed}.npz")
                if os.path.exists(path):
                    saved = np.load(path)
                    cal, real = saved["cal"], saved["test"][:n_real]
                    fake = saved["test"][n_real:]
                    seconds = 0.0
                else:
                    selected_real = real_paths[np.concatenate([cal_idx, test_idx])]
                    real_all, real_seconds = predict_paths(selected_real, model, transform, device, seed)
                    fake_all, fake_seconds = predict_paths(fake_paths[fake_idx], model, transform, device, seed)
                    cal, real = real_all[:n_cal], real_all[n_cal:]
                    fake = fake_all
                    seconds = real_seconds + fake_seconds
                result = metric_arrays(cal, real, fake, path)
                entries.append(result)
                times.append(seconds)
                qs_cal, qs_real, qs_fake = qs_subset(qs_path, cal_pos, test_pos, fake_pos)
                qs_y = np.array([0] * n_real + [1] * n_fake)
                pair_entries[case] = (qs_y, scores := np.concatenate([real, fake]),
                                      np.concatenate([qs_real, qs_fake]))
                qs_result_path = os.path.join(OUT, "evaluations", f"qs_{case}_seed{seed}.npz")
                metric_arrays(qs_cal, qs_real, qs_fake, qs_result_path)
            per_seed.append(entries)
            delta, interval = paired_boot_macro_fast(pair_entries, n_boot=1000, seed=181000 + seed)
            pair_seed[str(seed)] = {"IAPL_minus_QS": delta, "CI95": interval}
        results["protocols"][name] = per_seed
        results["paired"][name] = pair_seed
        results["summary"][name] = summary(per_seed)
        results["timings"][name] = {"seconds_per_seed": times}
        with open(os.path.join(OUT, "iapl_same_protocol_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(f"IAPL summary {name}: {results['summary'][name]}", flush=True)
    with open(os.path.join(OUT, "iapl_same_protocol.json"), "w") as f:
        json.dump(results, f, indent=2)


def main():
    groups = tuple(os.environ.get("IAPL_GROUPS", ",".join(GROUPS)).split(","))
    if any(group not in GROUPS for group in groups):
        raise ValueError(groups)
    run(groups)


if __name__ == "__main__":
    main()
