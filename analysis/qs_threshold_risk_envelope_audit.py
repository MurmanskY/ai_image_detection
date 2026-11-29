"""复核风险包络记录数量、有限样本常数与汇总。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_threshold_risk_envelope as risk  # noqa: E402


def main():
    path = os.path.join(risk.OUT, "qs_threshold_risk_envelope.json")
    results = json.load(open(path))
    count = 0
    for group, methods in results["groups"].items():
        for method, entries in methods.items():
            for entry in entries:
                n = entry["n_calibration"]
                epsilon = np.sqrt(np.log(4.0 / risk.BETA) / (2.0 * n))
                margin = risk.ALPHA + 2 * epsilon
                assert np.isclose(entry["epsilon_per_CDF"], epsilon)
                assert np.isclose(entry["margin"], margin)
                assert 0 <= entry["lower"] <= entry["upper"] <= 1
                assert np.isclose(entry["width"], entry["upper"] - entry["lower"])
                assert entry["radius"] >= 0
                count += 1
    recomputed = risk.summarize(results["groups"])
    for group, methods in recomputed.items():
        for method, summary in methods.items():
            for key, value in summary.items():
                assert np.allclose(value, results["summary"][group][method][key])
    assert count == 105
    report = {"envelopes": count, "constants_and_summary_recomputed": True,
              "observed_coverage": float(np.mean([
                  entry["observed_covered"] for methods in results["groups"].values()
                  for entries in methods.values() for entry in entries])),
              "passed": True}
    with open(os.path.join(risk.OUT, "qs_threshold_risk_envelope_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
