"""独立复算 ImageNetV2 来源迁移、配对区间和适用尾部界。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_external_real_v2 as v2  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    results = json.load(open(os.path.join(v2.OUT, "qs_external_real_v2.json")))
    clip = np.load(v2.CLIP_PATH)["features"]
    assert clip.shape == (300, 768) and np.isfinite(clip).all()
    count, max_error = 0, 0.0
    for seed in protocol.SEEDS:
        for calibration in ("original", "v2"):
            n_cal = 3000 if calibration == "original" else 150
            n_real = 300 if calibration == "original" else 150
            for method in ("semantic", "quantile"):
                saved = np.load(v2.score_path(method, calibration, seed))
                archived = results["seeds"][str(seed)][calibration][method]
                assert len(saved["cal"]) == n_cal and len(saved["test"]) == n_real + 1000
                assert str(saved["calibration_source"]) == calibration
                if calibration == "v2":
                    assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
                    assert len(np.union1d(saved["external_cal_idx"], saved["external_test_idx"])) == 300
                threshold = conformal_tau(saved["cal"])
                assert np.isclose(threshold, saved["threshold"])
                recomputed = metric(saved["y"], saved["test"], n_real, threshold)
                real, fake = saved["test"][:n_real], saved["test"][n_real:]
                fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
                recomputed.update({
                    "FPR_one_sided_95_upper": wilson_interval(fp, n_real, z=1.6448536269514722)[1],
                    "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 1000,
                })
                for key, value in recomputed.items():
                    assert np.allclose(value, archived[key])
                diagnostics = archived["diagnostics"]
                if method == "semantic":
                    assert diagnostics["real_test_correction_tail"] == 0.0
                elif calibration == "v2":
                    assert diagnostics["real_test_correction_tail"] <= diagnostics["disagreement_bound"] + 1e-12
                max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                count += 1
            candidate = np.load(v2.score_path("quantile", calibration, seed))
            baseline = np.load(v2.score_path("semantic", calibration, seed))
            delta, interval = v2.paired_boot_macro_fast(
                {"v2": (candidate["y"], candidate["test"], baseline["test"])},
                n_boot=2000, seed=161000 + seed)
            paired = results["paired"][calibration][str(seed)]
            assert np.isclose(paired["quantile_minus_semantic"], delta)
            assert np.allclose(paired["CI95"], interval)
    recomputed = v2.summarize(results)
    for name, summary in recomputed.items():
        for key, value in summary.items():
            assert np.allclose(value, results["summary"][name][key])
    report = {"scores": count, "max_AUROC_error": max_error,
              "paired_intervals": 10, "feature_shape_checked": True,
              "tail_bounds": "V2 exchangeable calibration only; original-to-V2 shift not guaranteed",
              "summary_recomputed": True, "passed": True}
    with open(os.path.join(v2.OUT, "qs_external_real_v2_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
