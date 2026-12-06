import torch
import yaml

from baselines.dou import DoUScoreModel


class FakeDoU(torch.nn.Module):
    def forward(self, images):
        return torch.tensor([[1.0, 3.0]]).expand(len(images), -1)


def test_dou_score_is_generated_probability():
    model = DoUScoreModel(FakeDoU())
    scores = model(torch.zeros(2, 3, 4, 4))
    expected = torch.softmax(torch.tensor([1.0, 3.0]), dim=0)[1]
    assert scores.shape == (2,)
    assert torch.allclose(scores, expected.expand(2))


def test_dou_registry_records_official_transfer_protocol():
    with open("baselines/registry.yaml") as f:
        registry = yaml.safe_load(f)
    entry = registry["dou"]
    assert entry["code_origin"] == "official"
    assert entry["architecture_fidelity"] == "exact"
    assert entry["protocol_fidelity"] == "transfer"
    assert entry["score_type"] == "probability"
