"""独立审计 IAPL 三 seed 子样本、原始路径身份、QS 同子集与配对区间。"""

import glob
import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import iapl_same_protocol as same  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402


def load_raw_verified(paths, seed, expected_scores):
    expected = same.raw_path(paths, seed)
    candidates = [expected] if os.path.exists(expected) else []
    candidates += sorted(glob.glob(os.path.join(same.OUT, "raw", "*.npz")))
    canonical = [os.path.normpath(os.path.abspath(path)) for path in paths]
    for path in candidates:
        saved = np.load(path)
        saved_paths = [os.path.normpath(os.path.abspath(path)) for path in saved["paths"]]
        if saved_paths == canonical and np.allclose(saved["scores"], expected_scores):
            return saved
    raise FileNotFoundError(f"No raw cache with matching canonical paths and scores for seed={seed}")


def check(path, n_cal, n_real, n_fake):
    saved = np.load(path)
    assert len(saved["cal"]) == n_cal and len(saved["test"]) == n_real + n_fake
    threshold = conformal_tau(saved["cal"])
    assert np.isclose(threshold, saved["threshold"])
    y = np.array([0] * n_real + [1] * n_fake)
    assert np.array_equal(saved["y"], y)
    recomputed = metric(y, saved["test"], n_real, threshold)
    real, fake = saved["test"][:n_real], saved["test"][n_real:]
    fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
    recomputed.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, n_real, z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / n_fake,
        "ACC@0.5": float((np.sum(real <= 0.5) + np.sum(fake > 0.5)) / len(saved["test"])),
    })
    return recomputed, saved


def main():
    results = json.load(open(os.path.join(same.OUT, "iapl_same_protocol.json")))
    count, paired_count, max_error = 0, 0, 0.0
    for name in results["protocols"]:
        for seed_index, seed in enumerate(same.SEEDS):
            case_specs = [spec for spec in same.specs(results["config"]["groups"], seed)
                          if spec[0] == name]
            pair = {}
            for case_index, spec in enumerate(case_specs):
                case, real_paths, cal_idx, test_idx, fake_paths, fake_idx, _, n_cal, n_real, n_fake = spec
                cal_pos, test_pos, fake_pos = same.subset_positions(
                    case, seed, (n_cal, n_real, n_fake),
                    (len(cal_idx), len(test_idx), len(fake_idx)))
                cal_idx, test_idx, fake_idx = cal_idx[cal_pos], test_idx[test_pos], fake_idx[fake_pos]
                real_paths, fake_paths = np.asarray(real_paths), np.asarray(fake_paths)
                path = os.path.join(same.OUT, "evaluations", f"{case}_seed{seed}.npz")
                qs_path = os.path.join(same.OUT, "evaluations", f"qs_{case}_seed{seed}.npz")
                archived = results["protocols"][name][seed_index][case_index]
                recomputed, saved = check(path, n_cal, n_real, n_fake)
                qs_recomputed, qs_saved = check(qs_path, n_cal, n_real, n_fake)
                for key, value in recomputed.items():
                    assert np.allclose(value, archived[key])
                max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                selected_real = real_paths[np.concatenate([cal_idx, test_idx])]
                selected_fake = fake_paths[fake_idx]
                raw_real = load_raw_verified(
                    selected_real, seed, np.concatenate([saved["cal"], saved["test"][:n_real]]))
                raw_fake = load_raw_verified(selected_fake, seed, saved["test"][n_real:])
                y = np.array([0] * n_real + [1] * n_fake)
                pair[case] = (y, saved["test"], qs_saved["test"])
                count += 2
            delta, interval = paired_boot_macro_fast(pair, n_boot=1000, seed=181000 + seed)
            archived_pair = results["paired"][name][str(seed)]
            assert np.isclose(delta, archived_pair["IAPL_minus_QS"])
            assert np.allclose(interval, archived_pair["CI95"])
            paired_count += 1
        recomputed_summary = same.summary(results["protocols"][name])
        for key, value in recomputed_summary.items():
            assert np.allclose(value, results["summary"][name][key])
    assert count == 132 and paired_count == 66
    report = {"metrics_including_QS_same_subset": count,
              "paired_seed_comparisons": paired_count, "max_AUROC_error": max_error,
              "raw_path_identity_checked": True, "summary_recomputed": True, "passed": True}
    with open(os.path.join(same.OUT, "iapl_same_protocol_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
