"""QS-ACDD 的全阈值真实 FPR 风险包络及已保存分数验证。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis import cycle_arf_val_expanded as expanded  # noqa: E402
from analysis import qs_arf_seven_family as seven  # noqa: E402
from analysis import qs_codec_robustness as codec  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "qs_threshold_risk")
ALPHA, BETA = 0.05, 0.05


def logit(probabilities):
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(probabilities / (1 - probabilities))


def envelope_from_calibration(base_cal, adapted_cal, threshold, alpha=ALPHA, beta=BETA):
    base_cal = np.asarray(base_cal, dtype=np.float64)
    adapted_cal = np.asarray(adapted_cal, dtype=np.float64)
    assert base_cal.shape == adapted_cal.shape and base_cal.ndim == 1
    n = len(base_cal)
    correction = np.abs(adapted_cal - base_cal)
    radius = float(np.quantile(correction, 1 - alpha))
    epsilon = float(np.sqrt(np.log(4.0 / beta) / (2.0 * n)))
    margin = alpha + 2 * epsilon
    lower = float(np.clip(np.mean(base_cal > threshold + radius) - margin, 0, 1))
    upper = float(np.clip(np.mean(base_cal > threshold - radius) + margin, 0, 1))
    return {"n_calibration": n, "radius": radius, "epsilon_per_CDF": epsilon,
            "margin": margin, "lower": lower, "upper": upper,
            "width": upper - lower}


def evaluate_saved(base_path, adapted_path, real_count, archived_fpr):
    base, adapted = np.load(base_path), np.load(adapted_path)
    assert len(base["cal"]) == len(adapted["cal"])
    assert np.array_equal(base["external_cal_idx"], adapted["external_cal_idx"])
    assert np.array_equal(base["external_test_idx"], adapted["external_test_idx"])
    base_cal, adapted_cal = logit(base["cal"]), logit(adapted["cal"])
    threshold = float(logit(adapted["threshold"]))
    result = envelope_from_calibration(base_cal, adapted_cal, threshold)
    adapted_real = logit(adapted["test"][:real_count])
    base_real = logit(base["test"][:real_count])
    observed = float(np.mean(adapted_real > threshold))
    assert np.isclose(observed, archived_fpr)
    result.update({
        "threshold_logit": threshold, "observed_FPR": observed,
        "observed_covered": bool(result["lower"] - 1e-12 <= observed <= result["upper"] + 1e-12),
        "baseline_FPR_at_same_threshold": float(np.mean(base_real > threshold)),
        "real_test_correction_tail": float(np.mean(
            np.abs(adapted_real - base_real) > result["radius"])),
    })
    return result


def add_result(results, group, name, record):
    results["groups"].setdefault(group, {}).setdefault(name, []).append(record)


def summarize(groups):
    output = {}
    for group, methods in groups.items():
        output[group] = {}
        for method, entries in methods.items():
            output[group][method] = {
                "count": len(entries),
                "mean_radius": float(np.mean([entry["radius"] for entry in entries])),
                "mean_envelope_width": float(np.mean([entry["width"] for entry in entries])),
                "observed_coverage": float(np.mean([entry["observed_covered"] for entry in entries])),
                "mean_observed_FPR": float(np.mean([entry["observed_FPR"] for entry in entries])),
                "mean_baseline_FPR_same_threshold": float(np.mean([
                    entry["baseline_FPR_at_same_threshold"] for entry in entries])),
            }
    return output


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {"config": {
        "alpha": ALPHA, "beta": BETA,
        "theorem": "with probability at least 1-beta, for all thresholds simultaneously, empirical baseline FPR(t+radius)-alpha-2epsilon <= true adapted FPR(t) <= empirical baseline FPR(t-radius)+alpha+2epsilon",
        "confidence_allocation": "DKW beta/2 for baseline CDF and beta/2 for absolute-correction CDF",
        "note": "observed test coverage is descriptive; the high-probability bound is not a deterministic per-test-set assertion",
    }, "groups": {}}
    main_results = json.load(open(os.path.join(sensitivity.OUT, "qs_sensitivity.json")))
    for seed in protocol.SEEDS:
        record = evaluate_saved(
            sensitivity.score_path("semantic", seed), sensitivity.score_path("alpha_0.05", seed),
            2500, main_results["seeds"][str(seed)]["alpha_0.05"]["FPR"])
        add_result(results, "main_n3000", "quantile", record)
    expanded_results = json.load(open(os.path.join(expanded.OUT, "cycle_arf_val_expanded.json")))
    for seed in protocol.SEEDS:
        record = evaluate_saved(
            os.path.join(expanded.OUT, f"scores_semantic_seed{seed}.npz"),
            os.path.join(expanded.OUT, f"scores_quantile_seed{seed}.npz"),
            5000, expanded_results["seeds"][str(seed)]["quantile"]["FPR"])
        add_result(results, "expanded_n5000", "quantile", record)
    seven_results = json.load(open(os.path.join(seven.OUT, "qs_arf_seven_family.json")))
    for target in seven.TARGETS:
        for seed in seven.SEEDS:
            for method in ("fusion_plain", "fusion_quantile_gate"):
                record = evaluate_saved(
                    seven.score_path(target, "semantic", seed), seven.score_path(target, method, seed),
                    300, seven_results["seeds"][str(seed)][target][method]["FPR"])
                add_result(results, "seven_family_n200", method, record)
    codec_results = json.load(open(os.path.join(codec.OUT, "qs_codec_robustness.json")))
    for quality in ("original",) + codec.CODECS:
        label = quality if quality == "original" else f"jpeg{quality}"
        calibration = "original" if quality == "original" else "codec"
        for seed in protocol.SEEDS:
            base = os.path.join(codec.OUT, f"scores_{label}_semantic_{calibration}_seed{seed}.npz")
            adapted = os.path.join(codec.OUT, f"scores_{label}_quantile_{calibration}_seed{seed}.npz")
            archived = codec_results["codecs"][str(quality)]["quantile"][calibration][str(seed)]["FPR"]
            record = evaluate_saved(base, adapted, 500, archived)
            add_result(results, f"codec_{label}_n500", "quantile", record)
    results["summary"] = summarize(results["groups"])
    with open(os.path.join(OUT, "qs_threshold_risk_envelope.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
