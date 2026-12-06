"""独立复核 CIGS P2 的七家族逐图分数、宏平均与配对区间。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "causal_information_gain_p2")


def main():
    archived = json.load(open(os.path.join(OUT, "causal_information_gain_p2.json")))
    case_count = score_count = interval_count = 0
    max_auroc_error = max_delta_error = max_interval_error = 0.0
    for seed in fc.iapl.SEEDS:
        entries = {}
        for metadata in fc.cases(seed):
            if metadata["group"] != "seven":
                continue
            case = metadata["case"]
            data = np.load(os.path.join(OUT, f"{case}_seed{seed}.npz"))
            y = data["y"]
            assert y.shape == (metadata["n_real"] + metadata["n_fake"],)
            assert np.array_equal(y, np.array([0] * metadata["n_real"] + [1] * metadata["n_fake"]))
            prada = np.max(np.stack([data[f"prada_{model}"] for model in metadata["bank"]], axis=1), axis=1)
            scores = {"cigs": data["cigs"], "prada": prada, "qs": data["qs"]}
            for values in scores.values():
                assert values.shape == y.shape
                assert np.isfinite(values).all()
                score_count += 1
            for model in metadata["bank"]:
                assert data[f"prada_{model}"].shape == y.shape
                assert np.isfinite(data[f"prada_{model}"]).all()
                score_count += 1
            for method, values in scores.items():
                auroc = float(roc_auc_score(y, values))
                expected = archived["seeds"][str(seed)][method]["per_case"][case]
                assert np.isclose(auroc, expected)
                max_auroc_error = max(max_auroc_error, abs(auroc - expected))
            entries[case] = (y, scores["cigs"], prada, scores["qs"])
            case_count += 1
        for method in ("cigs", "prada", "qs"):
            index = {"cigs": 1, "prada": 2, "qs": 3}[method]
            macro = float(np.mean([roc_auc_score(entry[0], entry[index])
                                   for entry in entries.values()]))
            expected = archived["seeds"][str(seed)][method]["macro_AUROC"]
            assert np.isclose(macro, expected)
            max_auroc_error = max(max_auroc_error, abs(macro - expected))
        for name, baseline_index, bootstrap_seed in (
                ("CIGS_minus_PRADA", 2, 231000 + seed),
                ("CIGS_minus_QS", 3, 232000 + seed)):
            delta, interval = paired_boot_macro_fast(
                {case: (entry[0], entry[1], entry[baseline_index])
                 for case, entry in entries.items()}, n_boot=2000, seed=bootstrap_seed)
            expected = archived["seeds"][str(seed)][name]
            assert np.isclose(delta, expected["delta"])
            assert np.allclose(interval, expected["CI95"])
            max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
            max_interval_error = max(max_interval_error,
                                     float(np.max(np.abs(np.asarray(interval) - expected["CI95"]))))
            interval_count += 1
    mean_delta = float(np.mean([archived["seeds"][str(seed)]["CIGS_minus_PRADA"]["delta"]
                                for seed in fc.iapl.SEEDS]))
    positive = sum(archived["seeds"][str(seed)]["CIGS_minus_PRADA"]["CI95"][0] > 0
                   for seed in fc.iapl.SEEDS)
    assert np.isclose(mean_delta, archived["decision"]["mean_delta"])
    assert positive == archived["decision"]["positive_CI_seeds"]
    assert archived["decision"]["GO"] == bool(mean_delta > 0.02 and positive >= 2)
    assert case_count == 21 and interval_count == 6
    report = {"case_archives": case_count, "score_arrays_checked": score_count,
              "paired_intervals_recomputed": interval_count,
              "max_AUROC_error": max_auroc_error, "max_delta_error": max_delta_error,
              "max_interval_error": max_interval_error, "passed": True}
    with open(os.path.join(OUT, "causal_information_gain_p2_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
