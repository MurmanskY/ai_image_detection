"""统一 real/fake 为无损 PNG，并保持类别/文本条件与逐像素内容不变。"""

import csv
import hashlib
import json
import os
import re
import sys

import numpy as np
from PIL import Image

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import iapl_same_protocol as iapl  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import dart_external_family_p0 as external  # noqa: E402
from analysis import dou_iapl_paired as paired  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "format_control")
ROOT = os.path.join(PROJ, "data", "format_control_png")
GROUPS = ("main", "three", "seven")
LABELS = None


def condition(path):
    global LABELS
    match = re.search(r"class_(\d+)", os.path.basename(path))
    if match:
        return int(match.group(1))
    match = re.search(r"ILSVRC2012_(?:val|test)_(\d+)", os.path.basename(path))
    if match:
        if LABELS is None:
            LABELS = protocol.val_labels()
        image_id = int(match.group(1))
        return int(LABELS[image_id]) if image_id in LABELS else None
    raise ValueError(f"cannot infer class condition: {path}")


def prompt_map(dataset):
    path = os.path.join(external.PROMPT_DIR, f"{dataset}.csv")
    with open(path, newline="") as f:
        return {row["image"]: row["prompt"] for row in csv.DictReader(f)}


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def cases(seed):
    output = []
    for group in GROUPS:
        specs = iapl.specs([group], seed)
        for case, real_paths, cal_idx, test_idx, fake_paths, fake_idx, qs_path, n_cal, n_real, n_fake in specs:
            cal_pos, test_pos, fake_pos = iapl.subset_positions(
                case, seed, (n_cal, n_real, n_fake),
                (len(cal_idx), len(test_idx), len(fake_idx)))
            cal_idx, test_idx, fake_idx = cal_idx[cal_pos], test_idx[test_pos], fake_idx[fake_pos]
            real_paths = np.asarray(real_paths)[np.concatenate([cal_idx, test_idx])]
            fake_paths = np.asarray(fake_paths)[fake_idx]
            if group == "main":
                bank = protocol.UNKNOWN_BANK
            elif group == "three":
                bank = iapl.three.base.BANKS[case]
            else:
                bank = external.available_models(case)
            output.append({
                "case": case, "group": group, "seed": seed,
                "real_paths": real_paths, "fake_paths": fake_paths,
                "n_cal": n_cal, "n_real": n_real, "n_fake": n_fake,
                "qs_path": qs_path, "dou_path": paired.dou_path(case, seed), "bank": tuple(bank),
            })
    return output


def case_root(case, seed):
    return os.path.join(ROOT, f"{case}_seed{seed}")


def save_png(source, target):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        pixels = rgb.tobytes()
        digest = hashlib.sha256(pixels).hexdigest()
        if not os.path.exists(target):
            rgb.save(target + ".tmp", format="PNG", compress_level=1)
            os.replace(target + ".tmp", target)
    with Image.open(target) as converted:
        assert converted.format == "PNG"
        assert converted.convert("RGB").tobytes() == pixels
    return digest


def prepare_case(metadata):
    case, seed = metadata["case"], metadata["seed"]
    root = case_root(case, seed)
    manifest_path = os.path.join(root, "manifest.json")
    if os.path.exists(manifest_path):
        return json.load(open(manifest_path))
    os.makedirs(root, exist_ok=True)
    prompts = prompt_map("real") if metadata["group"] == "seven" else None
    fake_prompts = prompt_map(case) if metadata["group"] == "seven" else None
    rows = []
    for role, paths in (("real", metadata["real_paths"]), ("fake", metadata["fake_paths"])):
        for index, source in enumerate(paths):
            source = os.path.normpath(source)
            target = os.path.join(root, role, f"{index:05d}.png")
            digest = save_png(source, target)
            prompts_for_image = prompts if role == "real" else fake_prompts
            rows.append({
                "role": role, "path": target, "source_path": source,
                "condition": condition(source),
                "prompt": prompts_for_image[stem(source)] if prompts_for_image else None,
                "pixel_sha256": digest,
            })
    manifest = {"config": {key: metadata[key] for key in
                           ("case", "group", "seed", "n_cal", "n_real", "n_fake", "bank")},
                "images": rows}
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def prepare_all():
    os.makedirs(OUT, exist_ok=True)
    report = {"cases": 0, "real": 0, "fake": 0, "format": "lossless PNG for both classes",
              "pixel_verified": True, "conditions_preserved": True}
    for seed in iapl.SEEDS:
        for metadata in cases(seed):
            manifest = prepare_case(metadata)
            assert len(manifest["images"]) == metadata["n_cal"] + metadata["n_real"] + metadata["n_fake"]
            report["cases"] += 1
            report["real"] += metadata["n_cal"] + metadata["n_real"]
            report["fake"] += metadata["n_fake"]
    with open(os.path.join(OUT, "format_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    prepare_all()
