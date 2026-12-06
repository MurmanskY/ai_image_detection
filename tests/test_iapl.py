import torch
import yaml

from baselines.iapl import binary_entropy


def test_iapl_binary_entropy_selects_six_official_views():
    torch.manual_seed(0)
    logits = torch.linspace(-2, 2, 32)
    loss, index = binary_entropy(logits, selection_p=0.2)
    assert index.shape == (6,)
    assert loss.ndim == 0 and torch.isfinite(loss)
    probabilities = logits.sigmoid()
    expected = probabilities[index].mean()
    expected_loss = -(expected * expected.log() + (1 - expected) * (1 - expected).log())
    assert torch.allclose(loss, expected_loss)


def test_iapl_registry_records_official_tta_transfer():
    with open("baselines/registry.yaml") as f:
        registry = yaml.safe_load(f)
    entry = registry["iapl"]
    assert entry["code_origin"] == "official"
    assert entry["architecture_fidelity"] == "exact"
    assert entry["protocol_fidelity"] == "transfer"
    assert entry["score_type"] == "probability"


def test_iapl_cross_source_specs_separate_calibration_and_test_paths():
    from analysis import iapl_same_protocol as same

    codec_cases = same.codec_specs(0)
    original = next(case for case in codec_cases if case[0] == "codec_jpeg95_original")
    recalibrated = next(case for case in codec_cases if case[0] == "codec_jpeg95_codec")
    _, real_paths, cal_idx, test_idx = original[:4]
    assert "val_large/0_real" in real_paths[cal_idx[0]]
    assert "val_codec/jpeg95" in real_paths[test_idx[0]]
    assert len(real_paths) == 2000
    assert recalibrated[2][0] < 1000 and recalibrated[3][0] < 1000

    v2_original = same.case_spec("v2", 0)[0]
    _, real_paths, cal_idx, test_idx = v2_original[:4]
    assert "val_large/0_real" in real_paths[cal_idx[0]]
    assert "imagenetv2/subset300" in real_paths[test_idx[0]]
