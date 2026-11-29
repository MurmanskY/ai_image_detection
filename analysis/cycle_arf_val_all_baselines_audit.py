"""独立复算 ARF validation 的 D3QE、Data Provenance 和 UnivFD 指标。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_baselines as baselines  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def check_entry(path, archived):
    saved = np.load(path)
    n_real = baselines.protocol.N_TEST_REAL
    assert len(saved["cal"]) == baselines.protocol.N_CAL
    assert len(saved["test"]) == n_real + baselines.protocol.N_FAKE
    assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
    tau = conformal_tau(saved["cal"])
    assert np.isclose(tau, saved["threshold"])
    recomputed = metric(saved["y"], saved["test"], n_real, tau)
    real, fake = saved["test"][:n_real], saved["test"][n_real:]
    fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
    recomputed.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, n_real, z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
    })
    for key, value in recomputed.items():
        assert np.allclose(value, archived[key])
    return abs(recomputed["AUROC"] - archived["AUROC"])


def main():
    counts, max_error = 0, 0.0
    with open(os.path.join(baselines.OUT, "cycle_arf_val_baselines.json")) as f:
        results = json.load(f)
    for seed in baselines.protocol.SEEDS:
        for method in baselines.METHODS:
            if method not in results["seeds"][str(seed)]:
                continue
            max_error = max(max_error, check_entry(
                baselines.score_path(method, seed), results["seeds"][str(seed)][method]))
            counts += 1
    recomputed = baselines.summarize(results)
    for method in recomputed:
        assert np.allclose(recomputed[method]["AUROC_per_seed"],
                           results["summary"][method]["AUROC_per_seed"])
    with open(os.path.join(univfd.OUT, "cycle_arf_val_univfd.json")) as f:
        uv_results = json.load(f)
    for seed in univfd.protocol.SEEDS:
        for method in univfd.METHODS:
            max_error = max(max_error, check_entry(
                os.path.join(univfd.OUT, f"scores_{method}_seed{seed}.npz"),
                uv_results["seeds"][str(seed)][method]))
            counts += 1
    uv_recomputed = univfd.summarize(uv_results)
    for method in univfd.METHODS:
        assert np.allclose(uv_recomputed[method]["AUROC_per_seed"],
                           uv_results["summary"][method]["AUROC_per_seed"])
    report = {"scores": counts, "max_AUROC_error": max_error,
              "summary_recomputed": True, "passed": True}
    with open(os.path.join(PROJ, "outputs", "cycle_arf_val_all_baselines_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
