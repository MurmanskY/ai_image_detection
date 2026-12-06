"""独立复核统一 PNG 的 D³QE 与 Data Provenance 指标。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis import dataprov_unknown_families as dp  # noqa: E402
from analysis.format_control_core_audit import check  # noqa: E402


def main():
    d3qe = json.load(open(os.path.join(fc.OUT, "d3qe", "format_control_d3qe.json")))
    dataprov = json.load(open(os.path.join(fc.OUT, "dataprov", "format_control_dataprov.json")))
    d3qe_count, dp_count, max_error = 0, 0, 0.0
    for seed in fc.iapl.SEEDS:
        for metadata in fc.cases(seed):
            if metadata["group"] != "three":
                continue
            case = metadata["case"]
            path = os.path.join(fc.OUT, "d3qe", f"scores_{case}_seed{seed}.npz")
            recomputed, _ = check(path, metadata["n_cal"], metadata["n_real"], metadata["n_fake"])
            archived = d3qe["cases"][case][str(seed)]
            for key, value in recomputed.items():
                assert np.allclose(value, archived[key])
            max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
            d3qe_count += 1
            for method in dp.SIGNALS:
                path = os.path.join(fc.OUT, "dataprov", f"scores_{case}_{method}_seed{seed}.npz")
                recomputed, _ = check(path, metadata["n_cal"], metadata["n_real"], metadata["n_fake"])
                archived = dataprov["cases"][case][str(seed)][method]
                for key, value in recomputed.items():
                    assert np.allclose(value, archived[key])
                max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                dp_count += 1
    assert d3qe_count == 9 and dp_count == 45
    report = {"d3qe_metrics": d3qe_count, "dataprov_metrics": dp_count,
              "max_AUROC_error": max_error, "passed": True}
    with open(os.path.join(fc.OUT, "mainstream_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
