"""独立复算扩大真实校准集实验的指标与修正尾部界。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_expanded as expanded  # noqa: E402
from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(expanded.OUT, "cycle_arf_val_expanded.json")) as f:
        results = json.load(f)
    counts, max_error = 0, 0.0
    for seed in protocol.SEEDS:
        provenance = np.load(os.path.join(expanded.OUT, f"provenance_seed{seed}.npz"))
        for model in acdd.BANK:
            assert len(provenance[f"{model}::arf_val_real"]) == 10000
            assert len(provenance[f"{model}::arf_val_fake"]) == 1000
        for method in ("semantic", "quantile"):
            saved = np.load(os.path.join(expanded.OUT, f"scores_{method}_seed{seed}.npz"))
            archived = results["seeds"][str(seed)][method]
            assert len(saved["cal"]) == 5000 and len(saved["test"]) == 6000
            assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
            assert len(np.union1d(saved["external_cal_idx"], saved["external_test_idx"])) == 10000
            tau = conformal_tau(saved["cal"])
            assert np.isclose(tau, saved["threshold"])
            recomputed = metric(saved["y"], saved["test"], 5000, tau)
            real, fake = saved["test"][:5000], saved["test"][5000:]
            fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
            recomputed.update({
                "FPR_one_sided_95_upper": wilson_interval(fp, 5000, z=1.6448536269514722)[1],
                "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 1000,
            })
            for key, value in recomputed.items():
                assert np.allclose(value, archived[key])
            diagnostics = archived["diagnostics"]
            assert diagnostics["real_test_correction_tail"] <= diagnostics["disagreement_bound"] + 1e-12
            if method == "semantic":
                assert diagnostics["real_test_correction_tail"] == 0.0
            else:
                expected = 0.05 + np.sqrt(np.log(2.0 / 0.05) / (2.0 * 5000))
                assert np.isclose(diagnostics["disagreement_bound"], expected)
            max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
            counts += 1
    recomputed = expanded.summarize(results)
    for method in ("semantic", "quantile"):
        for key, value in recomputed[method].items():
            assert np.allclose(value, results["summary"][method][key])
    report = {"scores": counts, "max_AUROC_error": max_error,
              "calibration": 5000, "test_real": 5000, "test_fake": 1000,
              "provenance_sizes_checked": True, "quantile_tail_bounds_checked": True,
              "summary_recomputed": True, "passed": True}
    with open(os.path.join(expanded.OUT, "cycle_arf_val_expanded_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
