"""DoU 与 IAPL 在完全相同随机子集上的配对 AUROC 比较。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import iapl_same_protocol as iapl  # noqa: E402
from analysis import dou_official as dou  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "dou_iapl_comparison")


def dou_path(case, seed):
    if case == "main":
        return os.path.join(dou.OUT, "main", f"evaluation_seed{seed}.npz")
    if case in iapl.three.TARGETS:
        return os.path.join(dou.OUT, "three", f"evaluation_{case}_seed{seed}.npz")
    if case in iapl.external.TARGETS:
        return os.path.join(dou.OUT, "seven", f"evaluation_{case}_seed{seed}.npz")
    if case.startswith("codec_"):
        parts = case.split("_")
        label, calibration = parts[1], parts[2]
        return os.path.join(dou.OUT, "codec", f"evaluation_{label}_{calibration}_seed{seed}.npz")
    if case.startswith("v2_"):
        calibration = case.removeprefix("v2_")
        return os.path.join(dou.OUT, "v2", f"evaluation_{calibration}_seed{seed}.npz")
    raise ValueError(case)


def compute(case, seed):
    spec = next(spec for spec in iapl.specs(iapl.GROUPS, seed) if spec[0] == case)
    _, _, cal_idx, test_idx, _, fake_idx, _, n_cal, n_real, n_fake = spec
    positions = iapl.subset_positions(case, seed, (n_cal, n_real, n_fake),
                                      (len(cal_idx), len(test_idx), len(fake_idx)))
    dou_cal, dou_real, dou_fake = iapl.qs_subset(dou_path(case, seed), *positions)
    candidate = np.load(os.path.join(iapl.OUT, "evaluations", f"{case}_seed{seed}.npz"))
    y = np.array([0] * n_real + [1] * n_fake)
    return {"IAPL": (y, candidate["test"], np.concatenate([dou_real, dou_fake])), "positions": positions}


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {"config": {"seeds": iapl.SEEDS, "bootstrap": 2000,
                          "protocol": "identical random subsets and images; IAPL minus DoU"},
               "comparisons": {}}
    for case in sorted({spec[0] for seed in iapl.SEEDS for spec in iapl.specs(iapl.GROUPS, seed)}):
        rows = {}
        for seed in iapl.SEEDS:
            computed = compute(case, seed)
            y, candidate, baseline = computed["IAPL"]
            delta, interval = paired_boot_macro_fast({case: (y, candidate, baseline)},
                                                    n_boot=2000, seed=191000 + seed)
            rows[str(seed)] = {"IAPL_minus_DoU": delta, "CI95": interval}
        results["comparisons"][case] = {
            "seeds": rows,
            "mean_delta": float(np.mean([row["IAPL_minus_DoU"] for row in rows.values()])),
            "positive_CI_seeds": sum(row["CI95"][0] > 0 for row in rows.values()),
            "negative_CI_seeds": sum(row["CI95"][1] < 0 for row in rows.values()),
        }
    with open(os.path.join(OUT, "dou_iapl_paired.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
