"""独立复核统一 PNG 的 QS/PRADA 指标。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis.format_control_core_audit import check  # noqa: E402


def main():
    results = json.load(open(os.path.join(fc.OUT, "provenance", "format_control_provenance.json")))
    count, max_error = 0, 0.0
    for seed in fc.iapl.SEEDS:
        for metadata in fc.cases(seed):
            case = metadata["case"]
            for method in ("qs", "prada"):
                path = os.path.join(fc.OUT, "provenance", "scores", f"{method}_{case}_seed{seed}.npz")
                recomputed, _ = check(path, metadata["n_cal"], metadata["n_real"], metadata["n_fake"])
                archived = results["cases"][case][str(seed)][method]
                for key, value in recomputed.items():
                    if key != "validation_AP" or method == "qs":
                        assert np.allclose(value, archived[key])
                max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                count += 1
    assert count == 66
    report = {"metrics": count, "max_AUROC_error": max_error, "passed": True}
    with open(os.path.join(fc.OUT, "provenance_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
