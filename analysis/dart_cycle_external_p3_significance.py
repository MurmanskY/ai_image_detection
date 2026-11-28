"""P3 residual-Q 与 Raw R 的逐图配对显著性复核。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_external_p3 as p3  # noqa: E402
from analysis.dart_cycle_condition_p0 import mean_ci  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402


def main():
    with open(os.path.join(p3.OUT, "dart_cycle_external_p3.json")) as f:
        results = json.load(f)
    output = {}
    for bank_mode in ("bank_excluded", "full_reference_bank"):
        mode_result = {"per_seed": {}, "per_target": {}}
        for seed in p3.SEEDS:
            paired = {}
            for target in p3.TARGETS:
                raw = np.load(os.path.join(p3.OUT, f"scores_{bank_mode}_{target}_raw_r_seed{seed}.npz"))
                residual = np.load(os.path.join(p3.OUT, f"scores_{bank_mode}_{target}_residual_q_seed{seed}.npz"))
                paired[target] = (raw["y"], residual["test"], raw["test"])
                delta, interval = paired_boot_macro_fast({target: paired[target]}, n_boot=2000,
                                                         seed=73000 + seed)
                mode_result["per_target"].setdefault(target, {})[str(seed)] = {
                    "residual_minus_raw_bootstrap": delta, "CI95": interval}
            delta, interval = paired_boot_macro_fast(paired, n_boot=2000, seed=72000 + seed)
            mode_result["per_seed"][str(seed)] = {"residual_minus_raw_bootstrap": delta,
                                                   "CI95": interval}
        empirical = [a - b for a, b in zip(
            results["summary"][bank_mode]["residual_q"]["macro_AUROC_per_seed"],
            results["summary"][bank_mode]["raw_r"]["macro_AUROC_per_seed"])]
        mode_result["mean_empirical_delta"] = float(np.mean(empirical))
        mode_result["paired_seed_delta_CI95"] = mean_ci(empirical)
        mode_result["positive_bootstrap_CI_seeds"] = int(sum(
            row["CI95"][0] > 0 for row in mode_result["per_seed"].values()))
        mode_result["negative_bootstrap_CI_seeds"] = int(sum(
            row["CI95"][1] < 0 for row in mode_result["per_seed"].values()))
        output[bank_mode] = mode_result
    with open(os.path.join(p3.OUT, "dart_cycle_external_p3_significance.json"), "w") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
