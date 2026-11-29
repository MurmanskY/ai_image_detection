"""独立复算 QS-ACDD 跨 JPEG codec 指标与修正尾部界。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_codec_robustness as codec  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(codec.OUT, "qs_codec_robustness.json")) as f:
        results = json.load(f)
    counts, max_error = 0, 0.0
    for quality in ("original",) + codec.CODECS:
        calibrations = ("original",) if quality == "original" else ("original", "codec")
        label = quality if quality == "original" else f"jpeg{quality}"
        if quality != "original":
            with open(os.path.join(codec.codec_root(quality), "manifest.json")) as f:
                manifest = json.load(f)
            paths = [row["path"] for rows in manifest.values() for row in rows]
            assert len(paths) == codec.N_REAL + codec.N_FAKE
            assert len(set(paths)) == len(paths)
            assert all("/0_real/" in row["source_path"] for row in manifest["arf_val_real"])
            assert all("/1_fake/" in row["source_path"] for row in manifest["arf_val_fake"])
            clip = np.load(os.path.join(codec.OUT, f"clip_jpeg{quality}.npz"))
            assert not np.allclose(clip["arf_val_real"][:codec.N_FAKE], clip["arf_val_fake"])
        for calibration in calibrations:
            for method in ("semantic", "quantile"):
                for seed in protocol.SEEDS:
                    name = f"scores_{label}_{method}_{calibration}_seed{seed}.npz"
                    saved = np.load(os.path.join(codec.OUT, name))
                    archived = results["codecs"][str(quality)][method][calibration][str(seed)]
                    assert len(saved["cal"]) == 500 and len(saved["test"]) == 800
                    assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
                    assert len(np.union1d(saved["external_cal_idx"], saved["external_test_idx"])) == 1000
                    tau = conformal_tau(saved["cal"])
                    assert np.isclose(tau, saved["threshold"])
                    recomputed = metric(saved["y"], saved["test"], 500, tau)
                    real, fake = saved["test"][:500], saved["test"][500:]
                    fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                    recomputed.update({
                        "FPR_one_sided_95_upper": wilson_interval(fp, 500, z=1.6448536269514722)[1],
                        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 300,
                    })
                    for key, value in recomputed.items():
                        assert np.allclose(value, archived[key])
                    diagnostics = archived["diagnostics"]
                    if method == "semantic":
                        assert diagnostics["real_test_correction_tail"] == 0.0
                    else:
                        expected = 0.05 + np.sqrt(np.log(2.0 / 0.05) / (2.0 * 500))
                        assert np.isclose(diagnostics["disagreement_bound"], expected)
                        if quality == "original" or calibration == "codec":
                            assert diagnostics["real_test_correction_tail"] <= diagnostics["disagreement_bound"] + 1e-12
                    max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                    counts += 1
    recomputed = codec.summarize(results)
    for key, value in recomputed.items():
        for metric_name, metric_value in value.items():
            assert np.allclose(metric_value, results["summary"][key][metric_name])
    report = {"scores": counts, "max_AUROC_error": max_error,
              "codecs": list(codec.CODECS), "calibration": 500,
              "test_real": 500, "test_fake": 300,
              "quantile_tail_bounds_checked": "exchangeable original/codec-calibrated settings only",
              "distribution_shift_bounds_not_applicable": True, "summary_recomputed": True,
              "passed": True}
    with open(os.path.join(codec.OUT, "qs_codec_robustness_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
