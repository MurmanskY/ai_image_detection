"""QS 与 PRADA 在统一无损 PNG 上共享参考特征的严格未知评估。"""

import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import format_control as fc  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import coverage_dropout_external_families as three  # noqa: E402
from analysis import qs_arf_seven_family as seven  # noqa: E402
from analysis import dart_external_family_p0 as external  # noqa: E402
from analysis import dart_cycle_external_conditions as pseudo  # noqa: E402
from analysis import qs_codec_robustness as transform  # noqa: E402
from analysis import scale_p0 as prada  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from models.backbones import build_backbone  # noqa: E402

OUT = os.path.join(fc.OUT, os.environ.get("FORMAT_RUN_NAME", "provenance")
                   if os.environ.get("FORMAT_RUN_NAME") else "provenance")


def converted(metadata):
    case, seed = metadata["case"], metadata["seed"]
    manifest = json.load(open(os.path.join(fc.case_root(case, seed), "manifest.json")))
    rows = manifest["images"]
    real = [row for row in rows if row["role"] == "real"]
    fake = [row for row in rows if row["role"] == "fake"]
    return real, fake


def pseudo_conditions(dataset):
    labels = np.load(pseudo.label_path())[dataset]
    manifest = three.base.load_manifest()[dataset]
    return {os.path.normpath(os.path.join(PROJ, path)): int(label)
            for path, label in zip(manifest, labels)}


def pack_p3(path):
    features = torch.load(path, map_location="cpu", weights_only=False)
    quant = features["quant_err"].float().numpy()
    rec = features["rec_err"].float().numpy()
    lengths = features.get("scale_lengths") or [quant.shape[1]]
    quant = np.stack([row.reshape(len(lengths), -1).mean(axis=1) for row in quant])
    diff = np.zeros((len(quant), sum(lengths)), dtype=np.float32)
    return protocol.scale_tensor(diff, lengths, quant, rec)


def extract_reference(metadata, device):
    case, seed, group = metadata["case"], metadata["seed"], metadata["group"]
    real_rows, fake_rows = converted(metadata)
    real_paths = [row["path"] for row in real_rows]
    fake_paths = [row["path"] for row in fake_rows]
    expected = {"arf_val_real": len(real_paths), "arf_val_fake": len(fake_paths)}
    feature_dir = os.path.join(fc.OUT, "provenance", "features", f"{case}_seed{seed}")
    os.makedirs(feature_dir, exist_ok=True)
    if group in ("main", "three"):
        original_source, original_dir = protocol.source_data, protocol.FEATURE_DIR
        protocol.FEATURE_DIR = feature_dir
        if group == "three":
            real_conditions = pseudo_conditions("ImageNet_real")
            fake_conditions = pseudo_conditions(case)
            conditions = {"arf_val_real": np.asarray([real_conditions[os.path.normpath(row["source_path"])] for row in real_rows]),
                          "arf_val_fake": np.asarray([fake_conditions[os.path.normpath(row["source_path"])] for row in fake_rows])}
        else:
            conditions = {"arf_val_real": np.asarray([row["condition"] for row in real_rows]),
                          "arf_val_fake": np.asarray([row["condition"] for row in fake_rows])}
        protocol.source_data = lambda: ({"arf_val_real": real_paths, "arf_val_fake": fake_paths}, conditions)
        protocol.COUNTS.update(expected)
        os.environ["DART_VAL_DATASETS"] = "arf_val_real,arf_val_fake"
        try:
            for model in metadata["bank"]:
                protocol.extract_model(model)
            raw_paths = {model: protocol.feature_path("arf_val_real", model) for model in metadata["bank"]}
            raw_fake_paths = {model: protocol.feature_path("arf_val_fake", model) for model in metadata["bank"]}
            if group == "three":
                real_packed = {model: pack_p3(raw_paths[model]) for model in metadata["bank"]}
                fake_packed = {model: pack_p3(raw_fake_paths[model]) for model in metadata["bank"]}
            else:
                real_packed = {model: protocol.pack("arf_val_real", model) for model in metadata["bank"]}
                fake_packed = {model: protocol.pack("arf_val_fake", model) for model in metadata["bank"]}
        finally:
            protocol.source_data, protocol.FEATURE_DIR = original_source, original_dir
            protocol.COUNTS.update({"arf_val_real": protocol.N_REAL, "arf_val_fake": protocol.N_FAKE})
    else:
        original_root, original_dir, original_prompt = external.DATA_ROOT, external.FEATURE_DIR, external.PROMPT_DIR
        original_real, original_fake = external.N_REAL, external.N_FAKE
        prompt_dir = os.path.join(fc.case_root(case, seed), "prompts")
        os.makedirs(prompt_dir, exist_ok=True)
        for dataset, rows in (("real", real_rows), ("fake", fake_rows)):
            with open(os.path.join(prompt_dir, f"{dataset}.csv"), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["image", "prompt"])
                writer.writeheader()
                for row in rows:
                    writer.writerow({"image": os.path.splitext(os.path.basename(row["path"]))[0],
                                     "prompt": row["prompt"]})
        external.DATA_ROOT = fc.case_root(case, seed)
        external.FEATURE_DIR = feature_dir
        external.PROMPT_DIR = prompt_dir
        external.N_REAL, external.N_FAKE = len(real_paths), len(fake_paths)
        try:
            for model in metadata["bank"]:
                external.extract_model(model, ("real", "fake"))
            real_packed = {model: external.pack_external("real", model) for model in metadata["bank"]}
            fake_packed = {model: external.pack_external("fake", model) for model in metadata["bank"]}
            raw_paths = {model: external.feature_path("real", model) for model in metadata["bank"]}
            raw_fake_paths = {model: external.feature_path("fake", model) for model in metadata["bank"]}
        finally:
            external.DATA_ROOT, external.FEATURE_DIR, external.PROMPT_DIR = original_root, original_dir, original_prompt
            external.N_REAL, external.N_FAKE = original_real, original_fake
    return real_packed, fake_packed, raw_paths, raw_fake_paths


@torch.inference_mode()
def extract_clip(paths, device):
    backbone, _ = build_backbone("clip_vit_l14")
    backbone.eval().to(device)
    from torchvision import transforms as T
    transform = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(),
                           T.Normalize(mean=univfd.CLIP_MEAN, std=univfd.CLIP_STD)])
    loader = DataLoader(univfd.Images(paths, transform), batch_size=64, num_workers=4, pin_memory=True)
    values = []
    for images in loader:
        values.append(backbone(images.to(device)).float().cpu().numpy())
    return np.concatenate(values)


def train_components(metadata):
    torch.set_default_dtype(torch.float32)
    torch.set_default_device("cpu")
    torch.set_float32_matmul_precision("highest")
    case, seed, group = metadata["case"], metadata["seed"], metadata["group"]
    if group == "main":
        clip = np.load(univfd.FEATURES)
        real_key, train_gens = "arf_val_real", univfd.TRAIN_GENS
        ref_idx, select_idx, _, _ = protocol.external_split(seed)
        train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
        provenance = dict(np.load(acdd.provenance_path(seed)))
        stack, dimension, adapter_seed = acdd.stack_provenance, 4, seed
    elif group == "three":
        clip = np.load(three.FEATURES)
        real_key, train_gens = "ImageNet_real", three.TRAIN_BY_TARGET[case]
        ref_idx, select_idx, _, _, _, _, _ = three.conditions.c2i.fixed_test_split(seed)
        train_idx, val_idx, _ = three.conditions.c2i.fake_split(seed)
        provenance = dict(np.load(three.provenance_path(seed)))
        stack, dimension, adapter_seed = three.stack, 3, seed + 100
    else:
        clip = np.load(seven.FEATURES)
        real_key, train_gens = "real", external.training_generators(case)
        ref_idx, select_idx, _, _, _, _, _ = external.fixed_splits(seed)
        train_idx, val_idx, _ = external.fixed_splits(seed)[4:]
        provenance = dict(np.load(seven.provenance_path(case, seed)))
        stack, dimension, adapter_seed = seven.stack, 4, seed + 100
    cache_path = os.path.join(fc.OUT, "provenance", "components", f"{case}_seed{seed}.pt")
    if os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        semantic_head = torch.nn.Linear(768, 1)
        adapter = torch.nn.Sequential(torch.nn.Linear(dimension * 2, 16), torch.nn.ReLU(),
                                      torch.nn.Linear(16, 1))
        semantic_head.load_state_dict(cached["semantic_head"])
        adapter.load_state_dict(cached["adapter"])
        return (semantic_head.eval(), adapter.eval(), cached["anchor_scale"],
                cached["baseline_ap"], cached["info"])
    semantic_train_x = [clip[real_key][ref_idx]]
    semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
    prov_train = [stack(provenance, real_key, ref_idx, metadata["bank"]) if group != "main"
                      else acdd.stack_provenance(provenance, real_key, ref_idx)]
    semantic_val_x = [clip[real_key][select_idx]]
    semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
    prov_val = [stack(provenance, real_key, select_idx, metadata["bank"]) if group != "main"
                    else acdd.stack_provenance(provenance, real_key, select_idx)]
    for generator in train_gens:
        semantic_train_x.append(clip[generator][train_idx])
        semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
        prov_train.append(stack(provenance, generator, train_idx, metadata["bank"]))
        semantic_val_x.append(clip[generator][val_idx])
        semantic_val_y.append(np.ones(len(val_idx), dtype=np.float32))
        prov_val.append(stack(provenance, generator, val_idx, metadata["bank"]))
    semantic_train_x = torch.tensor(np.concatenate(semantic_train_x), dtype=torch.float32)
    semantic_train_y = torch.tensor(np.concatenate(semantic_train_y), dtype=torch.float32)
    prov_train = torch.tensor(np.concatenate(prov_train), dtype=torch.float32)
    semantic_val_x = torch.tensor(np.concatenate(semantic_val_x), dtype=torch.float32)
    semantic_val_y = np.concatenate(semantic_val_y)
    prov_val = torch.tensor(np.concatenate(prov_val), dtype=torch.float32)
    for name, tensor in (("semantic_train", semantic_train_x), ("semantic_val", semantic_val_x),
                         ("prov_train", prov_train), ("prov_val", prov_val)):
        if not torch.isfinite(tensor).all():
            raise ValueError(f"non-finite {name}: {case}/{seed}")
    torch.manual_seed(seed)
    semantic_head, baseline_ap = univfd.train_linear(
        semantic_train_x.numpy(), semantic_train_y.numpy(),
        (semantic_val_x.numpy(), semantic_val_y), seed, device=torch.device("cpu"))
    semantic_head = semantic_head.cpu()
    anchor_before = acdd.validation_logit(semantic_head, None, semantic_val_x, prov_val)
    if not torch.isfinite(anchor_before).all():
        raise ValueError(f"non-finite semantic anchor: {case}/{seed}, AP={baseline_ap}")
    adapter, info = acdd.train_adapter(
        semantic_head, semantic_train_x, prov_train, semantic_train_y,
        semantic_val_x, prov_val, semantic_val_y, adapter_seed, True, provenance_dim=dimension)
    anchor_scale = acdd.validation_logit(
        semantic_head, None, semantic_val_x[:len(select_idx)], prov_val[:len(select_idx)]).std().item()
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save({"semantic_head": semantic_head.state_dict(), "adapter": adapter.state_dict(),
                "anchor_scale": anchor_scale, "baseline_ap": baseline_ap, "info": info}, cache_path)
    return semantic_head, adapter, anchor_scale, baseline_ap, info


def original_residualizers(metadata):
    case, seed, group = metadata["case"], metadata["seed"], metadata["group"]
    bank = metadata["bank"]
    if group == "main":
        ref_idx, select_idx, _, _ = protocol.external_split(seed)
        real_packed = {model: protocol.pack("arf_val_real", model) for model in bank}
        residualizers = acdd.fit_residualizers(real_packed, ref_idx, select_idx, bank=bank)
        values_fn = acdd.model_values
    elif group == "three":
        ref_idx, select_idx, _, _, _, _, _ = three.conditions.c2i.fixed_test_split(seed)
        real_packed = {model: three.base.pack("ImageNet_real", model) for model in bank}
        residualizers = {model: three.ConditionalResidualizer("q").fit(
            [real_packed[model][i] for i in ref_idx], [real_packed[model][i] for i in select_idx])
            for model in bank}
        values_fn = three.model_values
    else:
        ref_idx, select_idx, _, _, _, _, _ = external.fixed_splits(seed)
        arf = seven.source.torch_load(os.path.join(external.OUT, "packed_cycle.pt"))
        real_packed = {model: arf["real", model] for model in bank}
        residualizers = {model: {"q": seven.ConditionalResidualizer("q").fit(
            [real_packed[model][i] for i in ref_idx], [real_packed[model][i] for i in select_idx]),
            "lq": seven.ConditionalResidualizer("lq").fit(
            [real_packed[model][i] for i in ref_idx], [real_packed[model][i] for i in select_idx])}
            for model in bank}
        values_fn = acdd.model_values
    center, scale = {}, {}
    for model in bank:
        values = np.stack([values_fn(residualizers[model], image) for image in real_packed[model]])
        center[model] = values[ref_idx].mean(axis=0)
        scale[model] = values[ref_idx].std(axis=0) + 1e-6
    return residualizers, center, scale, values_fn


def evaluate(metadata, device):
    case, seed, group = metadata["case"], metadata["seed"], metadata["group"]
    semantic_head, adapter, anchor_scale, baseline_ap, info = train_components(metadata)
    real_packed, fake_packed, raw_real, raw_fake = extract_reference(metadata, device)
    real_rows, fake_rows = converted(metadata)
    real_clip = extract_clip([row["path"] for row in real_rows], device)
    fake_clip = extract_clip([row["path"] for row in fake_rows], device)
    residualizers, center, scale, values_fn = original_residualizers(metadata)
    arrays = {}
    for name, packed in (("real", real_packed), ("fake", fake_packed)):
        for model in metadata["bank"]:
            values = np.stack([values_fn(residualizers[model], image) for image in packed[model]])
            arrays[f"{model}::{name}"] = (values - center[model]) / scale[model]
    real_prov = np.stack([arrays[f"{model}::real"] for model in metadata["bank"]], axis=1)
    fake_prov = np.stack([arrays[f"{model}::fake"] for model in metadata["bank"]], axis=1)
    real_tensor = torch.tensor(real_clip, dtype=torch.float32)
    fake_tensor = torch.tensor(fake_clip, dtype=torch.float32)
    n_cal = metadata["n_cal"]
    correction_scale, ratio, bound = acdd.quantile_calibration_scale(
        semantic_head, adapter, real_tensor[:n_cal], real_prov[:n_cal], anchor_scale=anchor_scale)
    real_all = acdd.validation_logit_scaled(
        semantic_head, adapter, real_tensor, real_prov, correction_scale).sigmoid().numpy()
    fake_all = acdd.validation_logit_scaled(
        semantic_head, adapter, fake_tensor, fake_prov, correction_scale).sigmoid().numpy()
    cal, real, fake = real_all[:n_cal], real_all[n_cal:], fake_all
    threshold = conformal_tau(cal)
    y = np.array([0] * len(real) + [1] * len(fake))
    scores = np.concatenate([real, fake])
    result = metric(y, scores, len(real), threshold)
    fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
    result.update({"FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                   "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
                   "ACC@0.5": float((np.sum(real <= 0.5) + np.sum(fake > 0.5)) / len(scores)),
                   "validation_AP": baseline_ap, "correction_scale": correction_scale,
                   "correction_ratio": ratio, "disagreement_bound": bound})
    os.makedirs(os.path.join(OUT, "scores"), exist_ok=True)
    path = os.path.join(OUT, "scores", f"qs_{case}_seed{seed}.npz")
    np.savez(path, y=y, test=scores, cal=cal, threshold=threshold)
    prada_real = np.max(np.stack([prada.prada_score(torch.load(raw_real[model], map_location="cpu",
        weights_only=False), model) for model in metadata["bank"]], axis=1), axis=1)
    prada_fake = np.max(np.stack([prada.prada_score(torch.load(raw_fake[model], map_location="cpu",
        weights_only=False), model) for model in metadata["bank"]], axis=1), axis=1)
    prada_cal, prada_real_test = prada_real[:n_cal], prada_real[n_cal:]
    prada_threshold = conformal_tau(prada_cal)
    prada_scores = np.concatenate([prada_real_test, prada_fake])
    prada_result = metric(y, prada_scores, len(prada_real_test), prada_threshold)
    fp, fn = int((prada_real_test > prada_threshold).sum()), int((prada_fake <= prada_threshold).sum())
    prada_result.update({"FPR_one_sided_95_upper": wilson_interval(
        fp, len(prada_real_test), z=1.6448536269514722)[1], "false_negatives": fn,
        "TPR_at_external_threshold": 1 - fn / len(prada_fake),
        "ACC@0.5": float((np.sum(prada_real_test <= 0.5) + np.sum(prada_fake > 0.5)) / len(prada_scores))})
    np.savez(os.path.join(OUT, "scores", f"prada_{case}_seed{seed}.npz"),
             y=y, test=prada_scores, cal=prada_cal, threshold=prada_threshold)
    return {"qs": result, "prada": prada_result}


def summarize(results):
    output = {}
    for case in results["cases"]:
        for method in ("qs", "prada"):
            entries = [results["cases"][case][str(seed)][method] for seed in fc.iapl.SEEDS]
            aucs = [entry["AUROC"] for entry in entries]
            output[f"{case}::{method}"] = {
                "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
                "std": float(np.std(aucs, ddof=1)),
                "FPR_range": [min(entry["FPR"] for entry in entries), max(entry["FPR"] for entry in entries)],
                "TPR@1%FPR": float(np.mean([entry["TPR@1%FPR"] for entry in entries])),
                "TPR@5%FPR": float(np.mean([entry["TPR@5%FPR"] for entry in entries])),
                "ACC@0.5": float(np.mean([entry["ACC@0.5"] for entry in entries])),
            }
    return output


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = tuple(os.environ.get("FORMAT_GROUPS", "main,three,seven").split(","))
    selected_cases = set(os.environ.get("FORMAT_CASES", "").split(",")) if os.environ.get("FORMAT_CASES") else None
    device = torch.device(os.environ.get("FORMAT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    os.environ["DART_VAL_GPU"] = os.environ.get("FORMAT_GPU", "0")
    os.environ["DART_P3_GPU"] = os.environ["DART_VAL_GPU"]
    os.environ["DART_GPU"] = os.environ["DART_VAL_GPU"]
    results = {"config": {"seeds": fc.iapl.SEEDS, "groups": groups,
                          "protocol": "original training; strict target exclusion; lossless PNG evaluation; adapted pseudo-conditions for P3 PRADA",
                          "example": True}, "cases": {}}
    partial_path = os.path.join(OUT, "format_control_provenance_partial.json")
    if os.path.exists(partial_path):
        results = json.load(open(partial_path))
    if selected_cases is not None:
        results["cases"] = {case: values for case, values in results["cases"].items()
                            if case in selected_cases}
    for seed in fc.iapl.SEEDS:
        for metadata in fc.cases(seed):
            if metadata["group"] not in groups:
                continue
            case = metadata["case"]
            if selected_cases is not None and case not in selected_cases:
                continue
            path = os.path.join(OUT, "scores", f"qs_{case}_seed{seed}.npz")
            if os.path.exists(path) and os.path.exists(os.path.join(OUT, "scores", f"prada_{case}_seed{seed}.npz")):
                evaluated = {}
                for method in ("qs", "prada"):
                    saved = np.load(os.path.join(OUT, "scores", f"{method}_{case}_seed{seed}.npz"))
                    evaluated[method] = fc.iapl.metric_arrays(
                        saved["cal"], saved["test"][:metadata["n_real"]],
                        saved["test"][metadata["n_real"]:],
                        os.path.join(OUT, "scores", f"{method}_{case}_seed{seed}.npz"))
                results["cases"].setdefault(case, {})[str(seed)] = evaluated
                continue
            evaluated = evaluate(metadata, device)
            results["cases"].setdefault(case, {})[str(seed)] = evaluated
            print(f"format-control {case} seed={seed}: " + "; ".join(
                f"{method}={entry['AUROC']:.4f}" for method, entry in evaluated.items()), flush=True)
            with open(os.path.join(OUT, "format_control_provenance_partial.json"), "w") as f:
                json.dump(results, f, indent=2)
    if results["cases"]:
        results["summary"] = summarize(results)
    with open(os.path.join(OUT, "format_control_provenance.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results.get("summary", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
