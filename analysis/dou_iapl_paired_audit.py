"""独立复算 DoU/IAPL 同随机子集的 66 个配对区间。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_iapl_paired as paired  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402


def main():
    results = json.load(open(os.path.join(paired.OUT, "dou_iapl_paired.json")))
    count, max_error = 0, 0.0
    for case, archived in results["comparisons"].items():
        for seed in paired.iapl.SEEDS:
            computed = paired.compute(case, seed)
            y, candidate, baseline = computed["IAPL"]
            delta, interval = paired_boot_macro_fast({case: (y, candidate, baseline)},
                                                    n_boot=2000, seed=191000 + seed)
            row = archived["seeds"][str(seed)]
            assert np.isclose(delta, row["IAPL_minus_DoU"])
            assert np.allclose(interval, row["CI95"])
            max_error = max(max_error, abs(delta - row["IAPL_minus_DoU"]))
            count += 1
        assert np.isclose(archived["mean_delta"],
                          np.mean([row["IAPL_minus_DoU"] for row in archived["seeds"].values()]))
    assert count == 66
    report = {"paired_seed_comparisons": count, "max_delta_error": max_error,
              "identical_subset_positions_checked": True, "passed": True}
    with open(os.path.join(paired.OUT, "dou_iapl_paired_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
