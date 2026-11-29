import json

import numpy as np
from PIL import Image

from analysis import qs_codec_robustness as codec


def test_transform_provenance_accepts_dataset_model_layout(monkeypatch):
    models = codec.protocol.UNKNOWN_BANK
    packed = {
        dataset: {model: [np.full(4, index + 1, dtype=np.float32) for index in range(2)]
                  for model in models}
        for dataset in ("real", "fake")
    }
    residualizers = {model: None for model in models}
    center = {model: np.zeros(4) for model in models}
    scale = {model: np.ones(4) for model in models}
    monkeypatch.setattr(codec.acdd, "model_values", lambda _residualizer, image: image)
    arrays = codec.transform_provenance(residualizers, packed, center, scale)
    assert set(arrays) == {f"{model}::{dataset}" for model in models for dataset in packed}
    for model in models:
        assert np.array_equal(arrays[f"{model}::real"], np.stack(packed["real"][model]))


def test_codec_prepare_keeps_real_and_fake_paths_distinct(tmp_path, monkeypatch):
    real = tmp_path / "real.png"
    fake = tmp_path / "fake.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(real)
    Image.fromarray(np.full((8, 8, 3), 255, dtype=np.uint8)).save(fake)
    manifest = {"arf_val_real": [{"path": str(real), "condition": 0}],
                "arf_val_fake": [{"path": str(fake), "condition": 1}]}
    output = tmp_path / "codec"
    monkeypatch.setattr(codec, "CODECS", (95,))
    monkeypatch.setattr(codec, "N_REAL", 1)
    monkeypatch.setattr(codec, "N_FAKE", 1)
    monkeypatch.setattr(codec, "codec_root", lambda _quality: str(output))
    monkeypatch.setattr(codec.protocol, "prepare", lambda: manifest)
    codec.prepare()
    saved = json.load(open(output / "manifest.json"))
    real_path = saved["arf_val_real"][0]["path"]
    fake_path = saved["arf_val_fake"][0]["path"]
    assert real_path != fake_path
    assert saved["arf_val_fake"][0]["source_path"] == str(fake)
    with Image.open(output / "00000.jpg") as image:
        assert np.asarray(image).mean() < 1
    with Image.open(output / "fake_00000.jpg") as image:
        assert np.asarray(image).mean() > 254
