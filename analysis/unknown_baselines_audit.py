"""独立复算 D³QE 与 Data Provenance 的三家族指标。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import d3qe_unknown_families as d3qe  # noqa: E402
from analysis import dataprov_unknown_families as dp  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def check(path, archived):
    saved = np.load(path)
    assert len(saved["cal"]) == 500 and len(saved["test"]) == 800
    assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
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
    return abs(recomputed["AUROC"] - archived["AUROC"])


def main():
    max_error, counts = 0.0, {"d3qe": 0, "dataprov": 0}
    with open(os.path.join(d3qe.OUT, "d3qe_unknown_families.json")) as f:
        d_results = json.load(f)
    for seed in d_results["config"]["seeds"]:
        for target in d_results["seeds"][str(seed)]:
            max_error = max(max_error, check(d3qe.score_path(target, seed),
                                            d_results["seeds"][str(seed)][target]))
            counts["d3qe"] += 1
    d_recomputed = d3qe.summarize(d_results)
    assert np.isclose(d_recomputed["mean"], d_results["summary"]["mean"])
    with open(os.path.join(dp.OUT, "dataprov_unknown_families.json")) as f:
        p_results = json.load(f)
    for seed in dp.SEEDS:
        for bank_mode in ("bank_excluded", "target_family_available"):
            for target in dp.TARGETS:
                for method in dp.SIGNALS:
                    max_error = max(max_error, check(
                        dp.score_path(bank_mode, target, method, seed),
                        p_results["seeds"][str(seed)][bank_mode][target][method]))
                    counts["dataprov"] += 1
    p_recomputed = dp.summarize(p_results)
    for bank_mode in p_recomputed:
        for method in dp.SIGNALS:
            assert np.isclose(p_recomputed[bank_mode][method]["mean"],
                              p_results["summary"][bank_mode][method]["mean"])
    report = {"counts": counts, "max_AUROC_error": max_error,
              "summary_recomputed": True, "passed": True}
    filename = "unknown_baselines_audit_large.json" if os.environ.get("D3QE_LARGE_FAKE") \
        else "unknown_baselines_audit.json"
    with open(os.path.join(PROJ, "outputs", filename), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
