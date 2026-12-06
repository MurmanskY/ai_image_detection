"""独立审计 DoU 缓存身份、直接前向等价性、110 个指标与配对 QS 区间。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_same_protocol as same  # noqa: E402
from analysis import dou_official as dou  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402


def check_metric(path, archived, n_real, n_fake):
    saved = np.load(path)
    assert len(saved["test"]) == n_real + n_fake
    assert np.array_equal(saved["y"], np.array([0] * n_real + [1] * n_fake))
    threshold = conformal_tau(saved["cal"])
    assert np.isclose(threshold, saved["threshold"])
    recomputed = metric(saved["y"], saved["test"], n_real, threshold)
    real, fake = saved["test"][:n_real], saved["test"][n_real:]
    fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
    recomputed.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, n_real, z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / n_fake,
        "ACC@0.5": float((np.sum(real <= 0.5) + np.sum(fake > 0.5)) / len(saved["test"])),
    })
    for key, value in recomputed.items():
        assert np.allclose(value, archived[key])
    return abs(recomputed["AUROC"] - archived["AUROC"])


def check_cache(groups):
    datasets, images, score_count = 0, 0, 0
    for group in groups:
        for dataset, paths in same.paths_for(group).items():
            shards = dou.dataset_shards(group, dataset)
            stored_paths = []
            for shard in shards:
                features = dou.load_moment_shard(shard)
                assert dou.torch.isfinite(features["mu"]).all()
                assert dou.torch.isfinite(features["logvar"]).all()
                stored_paths.extend(features["paths"].tolist())
            canonical_stored = [os.path.normpath(path) for path in stored_paths]
            canonical_expected = [os.path.normpath(path) for path in paths]
            assert canonical_stored == canonical_expected
            for seed in same.SEEDS:
                scores = np.load(dou.score_path(group, dataset, seed))
                assert len(scores) == len(paths) and np.isfinite(scores).all()
                score_count += 1
            datasets += 1
            images += len(paths)
    return {"datasets": datasets, "images": images, "score_arrays": score_count}


def paired_check(entries, archived, seed):
    delta, interval = paired_boot_macro_fast(entries, n_boot=2000, seed=171000 + seed)
    assert np.isclose(delta, archived["DoU_minus_QS"])
    assert np.allclose(interval, archived["CI95"])


def main():
    results = json.load(open(os.path.join(dou.OUT, "dou_same_protocol.json")))
    equivalence = json.load(open(os.path.join(dou.OUT, "direct_cache_equivalence.json")))
    assert equivalence["passed"] and equivalence["max_error"] <= 1e-5
    cache = check_cache(results["config"]["groups"])
    metric_count, max_error = 0, 0.0
    paired_count = 0
    groups = results["config"]["groups"]
    if "main" in groups:
        for index, seed in enumerate(same.SEEDS):
            path = os.path.join(dou.OUT, "main", f"evaluation_seed{seed}.npz")
            entry = results["protocols"]["main"][index][0]
            max_error = max(max_error, check_metric(path, entry, 2500, 1000))
            metric_count += 1
            qs = np.load(same.sensitivity.score_path("alpha_0.05", seed))
            pair = {"main": (qs["y"], np.load(path)["test"], qs["test"])}
            paired_check(pair, results["paired"]["main"][str(seed)], seed)
            paired_count += 1
    if "three" in groups:
        for index, seed in enumerate(same.SEEDS):
            pair = {}
            for target_index, target in enumerate(same.three.TARGETS):
                path = os.path.join(dou.OUT, "three", f"evaluation_{target}_seed{seed}.npz")
                entry = results["protocols"]["three"][index][target_index]
                max_error = max(max_error, check_metric(path, entry, 500, 300))
                metric_count += 1
                qs = np.load(same.three.score_path(target, "fusion_quantile_gate", seed))
                pair[target] = (qs["y"], np.load(path)["test"], qs["test"])
            paired_check(pair, results["paired"]["three"][str(seed)], seed)
            paired_count += 1
    if "seven" in groups:
        for index, seed in enumerate(same.SEEDS):
            pair = {}
            for target_index, target in enumerate(same.external.TARGETS):
                path = os.path.join(dou.OUT, "seven", f"evaluation_{target}_seed{seed}.npz")
                entry = results["protocols"]["seven"][index][target_index]
                max_error = max(max_error, check_metric(path, entry, 300, 100))
                metric_count += 1
                qs = np.load(same.seven.score_path(target, "fusion_quantile_gate", seed))
                pair[target] = (qs["y"], np.load(path)["test"], qs["test"])
            paired_check(pair, results["paired"]["seven"][str(seed)], seed)
            paired_count += 1
    if "codec" in groups:
        for quality in ("original",) + same.codec.CODECS:
            label = quality if quality == "original" else f"jpeg{quality}"
            calibrations = ("original",) if quality == "original" else ("original", "codec")
            for calibration in calibrations:
                name = f"codec_{label}_{calibration}"
                for index, seed in enumerate(same.SEEDS):
                    path = os.path.join(dou.OUT, "codec", f"evaluation_{label}_{calibration}_seed{seed}.npz")
                    entry = results["protocols"][name][index][0]
                    max_error = max(max_error, check_metric(path, entry, 500, 300))
                    metric_count += 1
                    qs = np.load(os.path.join(same.codec.OUT,
                        f"scores_{label}_quantile_{calibration}_seed{seed}.npz"))
                    pair = {label: (qs["y"], np.load(path)["test"], qs["test"])}
                    paired_check(pair, results["paired"][name][str(seed)], seed)
                    paired_count += 1
    if "v2" in groups:
        for calibration in ("original", "v2"):
            name = f"v2_{calibration}"
            n_real = 300 if calibration == "original" else 150
            for index, seed in enumerate(same.SEEDS):
                path = os.path.join(dou.OUT, "v2", f"evaluation_{calibration}_seed{seed}.npz")
                entry = results["protocols"][name][index][0]
                max_error = max(max_error, check_metric(path, entry, n_real, 1000))
                metric_count += 1
                qs = np.load(same.v2.score_path("quantile", calibration, seed))
                pair = {"v2": (qs["y"], np.load(path)["test"], qs["test"])}
                paired_check(pair, results["paired"][name][str(seed)], seed)
                paired_count += 1
    for name, entries in results["protocols"].items():
        recomputed = same.summary(entries)
        for key, value in recomputed.items():
            assert np.allclose(value, results["summary"][name][key])
    assert metric_count == 110 and paired_count == 70
    report = {"metrics": metric_count, "paired_seed_comparisons": paired_count,
              "max_AUROC_error": max_error, "cache": cache,
              "direct_cache_max_error": equivalence["max_error"],
              "summary_recomputed": True, "passed": True}
    with open(os.path.join(dou.OUT, "dou_same_protocol_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
