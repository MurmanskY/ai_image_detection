"""独立复核统一 PNG 的 DoU/IAPL 指标与配对区间。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402


def check(path, n_cal, n_real, n_fake):
    saved = np.load(path)
    assert len(saved["cal"]) == n_cal and len(saved["test"]) == n_real + n_fake
    threshold = conformal_tau(saved["cal"])
    assert np.isclose(threshold, saved["threshold"])
    y = np.array([0] * n_real + [1] * n_fake)
    assert np.array_equal(saved["y"], y)
    result = metric(y, saved["test"], n_real, threshold)
    real, fake = saved["test"][:n_real], saved["test"][n_real:]
    fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
    result.update({"FPR_one_sided_95_upper": wilson_interval(fp, n_real, z=1.6448536269514722)[1],
                   "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / n_fake,
                   "ACC@0.5": float((np.sum(real <= 0.5) + np.sum(fake > 0.5)) / len(saved["test"]))})
    return result, saved


def main():
    results = {}
    for method in ("dou", "iapl"):
        results[method] = json.load(open(os.path.join(
            fc.OUT, method, "format_control_core.json")))
    count, paired_count, max_error = 0, 0, 0.0
    for seed in fc.iapl.SEEDS:
        for metadata in fc.cases(seed):
            case = metadata["case"]
            n_cal, n_real, n_fake = metadata["n_cal"], metadata["n_real"], metadata["n_fake"]
            paths = {}
            for method in ("dou", "iapl"):
                path = os.path.join(fc.OUT, method, "evaluations", f"{method}_{case}_seed{seed}.npz")
                recomputed, saved = check(path, n_cal, n_real, n_fake)
                archived = results[method]["cases"][case][str(seed)][method]
                for key, value in recomputed.items():
                    assert np.allclose(value, archived[key])
                max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                paths[method] = saved
                count += 1
            delta, interval = paired_boot_macro_fast(
                {case: (paths["dou"]["y"], paths["iapl"]["test"], paths["dou"]["test"])},
                n_boot=2000, seed=201000 + seed)
            paired_count += 1
    assert count == 66 and paired_count == 33
    report = {"metrics": count, "paired_seed_comparisons": paired_count,
              "max_AUROC_error": max_error, "passed": True}
    with open(os.path.join(fc.OUT, "format_control_core_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
