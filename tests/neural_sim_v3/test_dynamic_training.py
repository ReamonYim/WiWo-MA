"""Regression coverage for the held-out gate and dynamic supervision."""

from pathlib import Path
import json

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/research")
    )
    import pnwo_dynamic_train

    return torch, pnwo_dynamic_train


def test_test_payload_cannot_open_without_matching_freeze(tmp_path, study):
    torch, train = study
    test = tmp_path / "test"
    test.mkdir()
    (test / "manifest.json").write_text(
        json.dumps(
            {
                "split": "test",
                "paths": {str(i): "unread" for i in range(12)},
                "frozen_fit_sha256": "different-checkpoint",
            }
        )
    )
    for frozen in (None, tmp_path / "frozen.json"):
        if frozen is not None:
            frozen.write_text("{}")
        with pytest.raises(ValueError, match="exact model freeze"):
            train.load_fold(tmp_path, "test", torch.device("cpu"), frozen)


def test_dynamic_event_metrics_keep_trajectory_boundary(study):
    _, train = study
    known = np.ones((1, 1, 3), bool)
    before = np.array([[[False, True, True]]])
    after = np.array([[[True, False, True]]])
    samples = [
        ({"route": "r0", "step": 0}, before, before, known),
        ({"route": "r0", "step": 1}, after, after, known),
        ({"route": "r1", "step": 0}, before, before, known),
    ]
    result = train.classify_events(samples)
    assert result["birth"] == {"TP": 1, "FP": 0, "FN": 0, "f1": 1}
    assert result["death"] == {"TP": 1, "FP": 0, "FN": 0, "f1": 1}


def test_support_and_wave_share_parameter_budget_and_veto_empty_geometry(study):
    torch, train = study
    from pnwo_dynamic_jones import channel

    physics = train.model_class("jones")(22)
    direct = train.model_class("direct")(22)
    assert sum(p.numel() for p in physics.parameters()) == 1043
    assert sum(p.numel() for p in direct.parameters()) == 1043
    values = dict(
        dims=torch.tensor([2, 3]),
        carrier=torch.tensor(2.8e9, dtype=torch.float64),
        offsets=torch.arange(4, dtype=torch.float64),
        inverse=torch.tensor([[0, 1, 2]]),
    )
    actor = dict(rotation_matrix=torch.eye(3), velocity_m_s=torch.zeros(3))
    h, scores = channel(physics, values, actor, with_support=True)
    assert h.shape == (1, 2, 3, 4) and not h.any()
    assert (scores < 0).all()
    assert not h.requires_grad
