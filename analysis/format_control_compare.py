"""汇总原格式与统一 PNG 的同图差值及各方法相对 QS 的配对差异。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis import iapl_same_protocol as iapl  # noqa: E402
from analysis import dou_iapl_paired as paired  # noqa: E402
from analysis import d3qe_unknown_families as d3qe  # noqa: E402
from analysis import dataprov_unknown_families as dp  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(fc.OUT, "comparison")
METHODS = ("qs", "dou", "iapl", "d3qe", "dataprov", "prada")


def new_score(method, case, seed):
    if method in ("dou", "iapl"):
        return np.load(os.path.join(fc.OUT, method, "evaluations", f"{method}_{case}_seed{seed}.npz"))["test"]
    if method in ("qs", "prada"):
        return np.load(os.path.join(fc.OUT, "provenance", "scores", f"{method}_{case}_seed{seed}.npz"))["test"]
    if method == "d3qe":
        return np.load(os.path.join(fc.OUT, "d3qe", f"scores_{case}_seed{seed}.npz"))["test"]
    return np.load(os.path.join(fc.OUT, "dataprov", f"scores_{case}_combined_seed{seed}.npz"))["test"]


def positions(case, seed):
    spec = next(spec for spec in iapl.specs(fc.GROUPS, seed) if spec[0] == case)
    _, _, cal_idx, test_idx, _, fake_idx, _, n_cal, n_real, n_fake = spec
    return iapl.subset_positions(case, seed, (n_cal, n_real, n_fake),
                                 (len(cal_idx), len(test_idx), len(fake_idx)))


def original_score(method, case, seed):
    if method in ("qs", "iapl"):
        prefix = "qs_" if method == "qs" else ""
        return np.load(os.path.join(iapl.OUT, "evaluations", f"{prefix}{case}_seed{seed}.npz"))["test"]
    if method == "dou":
        _, _, baseline = paired.compute(case, seed)["IAPL"]
        return baseline
    pos = positions(case, seed)
    if method == "d3qe":
        return np.concatenate(iapl.qs_subset(d3qe.score_path(case, seed), *pos)[1:])
    if method == "dataprov":
        path = dp.score_path("bank_excluded", case, "combined", seed)
        return np.concatenate(iapl.qs_subset(path, *pos)[1:])
    if method == "prada" and case == "main":
        path = protocol.score_path("bank_excluded", "prada", seed)
        return np.concatenate(iapl.qs_subset(path, *pos)[1:])
    raise ValueError((method, case))


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {"config": {"seeds": fc.iapl.SEEDS, "bootstrap": 2000,
                          "protocol": "same images original versus lossless PNG; method versus QS on identical PNG"},
               "format_changes": {}, "versus_qs": {}}
    for seed in fc.iapl.SEEDS:
        for metadata in fc.cases(seed):
            case = metadata["case"]
            for method in METHODS:
                if method in ("d3qe", "dataprov") and metadata["group"] != "three":
                    continue
                new = new_score(method, case, seed)
                y = np.array([0] * metadata["n_real"] + [1] * metadata["n_fake"])
                if method != "prada" or case == "main":
                    original = original_score(method, case, seed)
                    delta, interval = paired_boot_macro_fast({case: (y, new, original)},
                                                            n_boot=2000, seed=211000 + seed)
                    results["format_changes"].setdefault(case, {}).setdefault(str(seed), {})[method] = {
                        "PNG_minus_original": delta, "CI95": interval}
                qs = new_score("qs", case, seed)
                delta, interval = paired_boot_macro_fast({case: (y, new, qs)},
                                                        n_boot=2000, seed=212000 + seed)
                results["versus_qs"].setdefault(case, {}).setdefault(str(seed), {})[method] = {
                    "method_minus_QS": delta, "CI95": interval}
            print(f"format comparison {case} seed={seed} complete", flush=True)
    with open(os.path.join(OUT, "format_control_comparison.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
