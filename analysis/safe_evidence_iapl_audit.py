"""独立复核 SAFE 与 IAPL 的同图分数、分组指标和配对区间。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import iapl_same_protocol as iapl  # noqa: E402
from analysis import dou_iapl_paired as paired  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_iapl")
SEEDS = iapl.SEEDS


def group_of(case):
    if case == "main": return "main"
    if case in iapl.three.TARGETS: return "three"
    if case in iapl.external.TARGETS: return "seven"
    if case.startswith("v2_"): return "v2"
    if case == "codec_original_original" or (case.startswith("codec_") and case.endswith("_codec")):
        return "codec_matched"
    return None


def main():
    archived = json.load(open(os.path.join(OUT, "safe_evidence_iapl.json")))
    cache = {}
    max_safe_error = max_auroc_error = max_delta_error = 0.0
    archive_count = interval_count = 0
    for case in sorted({spec[0] for seed in SEEDS for spec in iapl.specs(iapl.GROUPS, seed)}):
        for seed in SEEDS:
            spec = next(spec for spec in iapl.specs(iapl.GROUPS, seed) if spec[0] == case)
            _, _, cal_idx, test_idx, _, fake_idx, qs_path, n_cal, n_real, n_fake = spec
            positions = iapl.subset_positions(case, seed, (n_cal, n_real, n_fake),
                                              (len(cal_idx), len(test_idx), len(fake_idx)))
            dou_cal, dou_real, dou_fake = iapl.qs_subset(paired.dou_path(case, seed), *positions)
            qs_cal, qs_real, qs_fake = iapl.qs_subset(qs_path, *positions)
            pvalues = []
            for cal, test in ((dou_cal, np.concatenate([dou_real, dou_fake])),
                              (qs_cal, np.concatenate([qs_real, qs_fake]))):
                pvalues.append((1 + (cal[None, :] >= test[:, None]).sum(axis=1)) / (len(cal) + 1))
            safe = 0.5 * (0.5 * pvalues[0]**-0.5 + 0.5 * pvalues[1]**-0.5)
            saved = np.load(os.path.join(OUT, f"{case}_seed{seed}.npz"))
            assert np.allclose(saved["safe"], safe)
            max_safe_error = max(max_safe_error, float(np.max(np.abs(saved["safe"] - safe))))
            scores = {"SAFE": safe, "DoU": saved["dou"], "QS": saved["qs"], "IAPL": saved["iapl"]}
            y = np.array([0] * n_real + [1] * n_fake)
            for method, values in scores.items():
                auroc = float(roc_auc_score(y, values))
                expected = archived["cases"][case][str(seed)][method]["AUROC"]
                assert np.isclose(auroc, expected)
                max_auroc_error = max(max_auroc_error, abs(auroc - expected))
            cache[case, seed] = (y, scores)
            archive_count += 1
    for group in ("main", "three", "seven", "codec_matched", "v2"):
        cases = sorted({case for case, seed in cache if group_of(case) == group})
        for seed in SEEDS:
            entries = {case: cache[case, seed] for case in cases}
            for method in ("SAFE", "DoU", "QS", "IAPL"):
                macro = float(np.mean([roc_auc_score(entry[0], entry[1][method])
                                       for entry in entries.values()]))
                expected = archived["groups"][group]["seeds"][str(seed)][method]["macro_AUROC"]
                assert np.isclose(macro, expected)
                max_auroc_error = max(max_auroc_error, abs(macro - expected))
            for baseline, bootstrap_prefix in (("IAPL", 281), ("DoU", 282), ("QS", 283)):
                paired_entries = {case: (entry[0], entry[1]["SAFE"], entry[1][baseline])
                                  for case, entry in entries.items()}
                function = paired_boot_macro_fast
                if len({len(values[0]) for values in paired_entries.values()}) > 1:
                    from analysis.carf_a import paired_boot_macro
                    function = paired_boot_macro
                delta, interval = function(paired_entries, n_boot=2000,
                                           seed=bootstrap_prefix * 1000 + seed)
                expected = archived["groups"][group]["seeds"][str(seed)][f"SAFE_minus_{baseline}"]
                assert np.isclose(delta, expected["delta"]) and np.allclose(interval, expected["CI95"])
                max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
                interval_count += 1
        for method in ("SAFE", "DoU", "QS", "IAPL"):
            mean = float(np.mean([archived["groups"][group]["seeds"][str(seed)][method]["macro_AUROC"]
                                  for seed in SEEDS]))
            assert np.isclose(mean, archived["groups"][group]["summary"][method])
    decision = archived["decision"]
    go = bool(decision["codec_mean_SAFE_minus_IAPL"] >= 0.02
              and decision["codec_positive_CI_seeds"] == 3
              and decision["seven_mean_SAFE_minus_IAPL"] >= -0.005
              and decision["seven_CI_noninferior_seeds"] == 3
              and decision["main_mean_SAFE_minus_IAPL"] >= -0.005)
    assert go == archived["decision"]["GO"]
    report = {"score_archives": archive_count, "paired_intervals_recomputed": interval_count,
              "max_SAFE_error": max_safe_error, "max_AUROC_error": max_auroc_error,
              "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "safe_evidence_iapl_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
