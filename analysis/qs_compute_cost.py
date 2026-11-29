"""汇总 QS-ACDD 轻量头延迟与 AR 参考特征的实际分片耗时。"""

import json
import os
import re
import time

import numpy as np
import torch

PROJ = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(PROJ, "outputs", "qs_compute_cost")
MODELS = ("var_d20", "var_d30", "llamagen_b256", "llamagen_l256", "rar_l")
ROOTS = {
    "expanded": os.path.join(PROJ, "outputs", "cycle_arf_val_expanded", "features"),
    "codec": os.path.join(PROJ, "outputs", "qs_codec_robustness"),
    "original": os.path.join(PROJ, "outputs", "cycle_arf_val_protocol", "features"),
}
PATTERN = re.compile(r"dataset=(.+)_model=(.+)\.pt\.shard(\d+)\.pt$")


def extraction_stats(root):
    groups = {}
    if not os.path.isdir(root):
        return groups
    for directory, _, files in os.walk(root):
        for filename in files:
            match = PATTERN.search(filename)
            if not match:
                continue
            dataset, model, start = match.groups()
            path = os.path.join(directory, filename)
            relative = os.path.relpath(directory, root)
            key = (relative, dataset, model)
            groups.setdefault(key, []).append((int(start), os.stat(path).st_mtime))
    output = {}
    for (relative, dataset, model), shards in sorted(groups.items()):
        shards.sort()
        intervals = np.diff([mtime for _, mtime in shards])
        steady = intervals[(intervals > 0) & (intervals < 600)]
        entry = {"shards": len(shards), "steady_intervals": len(steady)}
        if len(steady):
            entry.update({
                "median_seconds_per_100_images": float(np.median(steady)),
                "p90_seconds_per_100_images": float(np.percentile(steady, 90)),
                "median_seconds_per_image": float(np.median(steady) / 100),
            })
        output[f"{relative}::{dataset}::{model}"] = entry
    return output


@torch.inference_mode()
def downstream_benchmark():
    torch.manual_seed(0)
    torch.set_num_threads(8)
    semantic = torch.nn.Linear(768, 1).eval()
    adapter = torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1)).eval()
    features = torch.randn(10000, 768)
    provenance = torch.randn(10000, 3, 4)
    for _ in range(2):
        for start in range(0, len(features), 500):
            x, p = features[start:start + 500], provenance[start:start + 500]
            aggregated = torch.cat([p.mean(dim=1), p.max(dim=1).values], dim=-1)
            semantic(x) + adapter(aggregated)
    timings = {"semantic": [], "quantile": []}
    for _ in range(7):
        start_time = time.perf_counter()
        for start in range(0, len(features), 500):
            semantic(features[start:start + 500])
        timings["semantic"].append(time.perf_counter() - start_time)
        start_time = time.perf_counter()
        for start in range(0, len(features), 500):
            x, p = features[start:start + 500], provenance[start:start + 500]
            aggregated = torch.cat([p.mean(dim=1), p.max(dim=1).values], dim=-1)
            semantic(x) + adapter(aggregated)
        timings["quantile"].append(time.perf_counter() - start_time)
    return {
        "device": "CPU", "threads": 8, "images": 10000, "batch_size": 500,
        "semantic_parameters": sum(p.numel() for p in semantic.parameters()),
        "adapter_parameters": sum(p.numel() for p in adapter.parameters()),
        "milliseconds_per_10000_images": {
            method: {"median": float(np.median(values) * 1000),
                     "min": float(min(values) * 1000), "max": float(max(values) * 1000)}
            for method, values in timings.items()
        },
        "scope": "downstream heads only; excludes CLIP, AR reference models, residualizer fitting and data loading",
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    report = {
        "protocol": "steady-state consecutive 100-image shard mtimes; intervals over 600s excluded as pauses; concurrent jobs, not isolated benchmarks",
        "downstream": downstream_benchmark(),
        "extraction": {name: extraction_stats(root) for name, root in ROOTS.items()},
    }
    with open(os.path.join(OUT, "qs_compute_cost.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["downstream"], indent=2), flush=True)


if __name__ == "__main__":
    main()
