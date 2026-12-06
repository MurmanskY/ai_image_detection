"""合并双 GPU 分组的 QS/PRADA 输出，保持各自分数与汇总一致。"""

import json
import os
import shutil
import sys

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis import format_control_provenance as provenance  # noqa: E402

OUT = os.path.join(fc.OUT, "provenance")
RUNS = ("main_three", "seven", "seven_b")


def main():
    os.makedirs(os.path.join(OUT, "scores"), exist_ok=True)
    merged = {"config": {"seeds": fc.iapl.SEEDS, "groups": fc.GROUPS,
                         "protocol": "lossless PNG; parallel main/three and seven groups; original training",
                         "parallel_runs": RUNS, "example": True},
              "cases": {}}
    for run in RUNS:
        source_root = os.path.join(fc.OUT, run)
        results = json.load(open(os.path.join(source_root, "format_control_provenance.json")))
        for case, seed_results in results["cases"].items():
            merged["cases"][case] = seed_results
            for seed in seed_results:
                for method in ("qs", "prada"):
                    filename = f"{method}_{case}_seed{seed}.npz"
                    shutil.copyfile(os.path.join(source_root, "scores", filename),
                                    os.path.join(OUT, "scores", filename))
    merged["summary"] = provenance.summarize(merged)
    with open(os.path.join(OUT, "format_control_provenance.json"), "w") as f:
        json.dump(merged, f, indent=2)
    print(json.dumps(merged["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
