"""SQA-ACDD P1：训练与证书均使用 Brier 风险。"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis import sqa_acdd as base
from analysis.sqa_training import train_adapter_brier


def main():
    base.acdd.train_adapter = train_adapter_brier
    base.OUT = os.path.join(base.PROJ, "outputs", "sqa_acdd_aligned")
    base.main()
    path = os.path.join(base.OUT, "sqa_acdd.json")
    results = json.load(open(path))
    results["config"]["protocol"] += "; P1 Brier-aligned adapter training and validation selection"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
