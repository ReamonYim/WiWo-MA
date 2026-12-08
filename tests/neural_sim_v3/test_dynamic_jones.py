from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def wave(monkeypatch):
    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts/research"))
    from pnwo_dynamic_jones import ActorJones, channel

    return torch, ActorJones, channel


def test_local_scatter_keeps_phase_and_static_paths_and_has_gradients(wave):
    torch, Jones, channel = wave
    offsets = np.arange(-32, 32, dtype=float) * 30_000
    packet = dict(
        inverse=[[0, 1], [0, 2]],
        dims=[1, 3],
        carrier=np.float64(2.8e9),
        offsets=offsets,
        o2_link=[0, 1, 2],
        o2_length=np.array([14.6, 15.0, 15.0005]),
        o2_source=np.array(
            [
                [
                    1,
                    0.2,
                ],
                [1, 0.2],
                [1, 0.2],
            ]
        ),
        o2_receiver=np.array([[0.7, -0.2], [0.7, -0.2], [0.7, -0.2]]),
        o2_transport=np.tile(np.eye(2), (3, 1, 1, 1)),
        o2_reflection=np.tile(
            [[-0.5 + 0.1j, 0.2 + 0.03j], [-0.25 - 0.1j, 0.4]], (3, 1, 1)
        ),
        o2_features=np.ones((3, 2, 11)),
        o2_actor_bounces=[[False, False], [False, True], [False, True]],
    )
    packet = {key: torch.as_tensor(array) for key, array in packet.items()}
    actor = dict(rotation_matrix=np.eye(3), velocity_m_s=[4.0, 0.0, 0.0])
    model = Jones()
    with pytest.raises(ValueError, match="Distances must be formed in Float64"):
        channel(model, dict(packet, o2_length=packet["o2_length"].float()), actor)
    known = channel(None, packet, actor)
    initialized = channel(model, packet, actor)
    torch.testing.assert_close(known, initialized, atol=1e-16, rtol=1e-12)
    c = 299792458.0
    f = 2.8e9
    d = packet["o2_length"].numpy()
    reflection = packet["o2_reflection"].numpy().prod(axis=1)
    scalar = (
        reflection * packet["o2_source"].numpy() * packet["o2_receiver"].numpy()
    ).sum(axis=-1)
    expected = scalar[:, None] * c / (4 * np.pi * f * d[:, None])
    expected = expected * np.exp(-2j * np.pi * ((f + offsets) / c) * d[:, None])
    np.testing.assert_allclose(
        known[0, 0].numpy(), expected[:2], atol=1e-15, rtol=2e-12
    )
    np.testing.assert_allclose(
        (known[1, 0] - known[0, 0]).numpy()[1],
        expected[2] - expected[1],
        atol=1e-15,
        rtol=2e-12,
    )
    with torch.no_grad():
        model.response[-1].bias.fill_(0.35)
    changed = channel(model, packet, actor)
    torch.testing.assert_close(known[:, :, 0], changed[:, :, 0], atol=1e-16, rtol=1e-12)
    assert float((known - changed).detach().abs().max()) > 1e-8
    changed.abs().square().sum().backward()
    assert float(model.response[-1].weight.grad.abs().max()) > 0
