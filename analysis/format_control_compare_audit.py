"""独立复核格式变化与方法对比的 270 个配对区间。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control_compare as comparison  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402


def main():
    results = json.load(open(os.path.join(comparison.OUT, "format_control_comparison.json")))
    format_count, qs_count, max_error = 0, 0, 0.0
    for seed in comparison.fc.iapl.SEEDS:
        for metadata in comparison.fc.cases(seed):
            case = metadata["case"]
            y = np.array([0] * metadata["n_real"] + [1] * metadata["n_fake"])
            for method in comparison.METHODS:
                if method in ("d3qe", "dataprov") and metadata["group"] != "three":
                    continue
                new = comparison.new_score(method, case, seed)
                if method != "prada" or case == "main":
                    original = comparison.original_score(method, case, seed)
                    delta, interval = paired_boot_macro_fast({case: (y, new, original)},
                                                            n_boot=2000, seed=211000 + seed)
                    archived = results["format_changes"][case][str(seed)][method]
                    assert np.isclose(delta, archived["PNG_minus_original"])
                    assert np.allclose(interval, archived["CI95"])
                    max_error = max(max_error, abs(delta - archived["PNG_minus_original"]))
                    format_count += 1
                qs = comparison.new_score("qs", case, seed)
                delta, interval = paired_boot_macro_fast({case: (y, new, qs)},
                                                        n_boot=2000, seed=212000 + seed)
                archived = results["versus_qs"][case][str(seed)][method]
                assert np.isclose(delta, archived["method_minus_QS"])
                assert np.allclose(interval, archived["CI95"])
                max_error = max(max_error, abs(delta - archived["method_minus_QS"]))
                qs_count += 1
    assert format_count == 120 and qs_count == 150
    report = {"format_change_comparisons": format_count, "versus_QS_comparisons": qs_count,
              "max_delta_error": max_error, "passed": True}
    with open(os.path.join(comparison.OUT, "format_control_comparison_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
