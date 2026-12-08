"""Protect the measured-anchor information boundary and physical readout."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def add_research(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/research")
    )


def test_live_cuda_wire_frames_round_trip():
    from pnwo_anchor_timing import receive, transmit

    field = np.array([1 + 2j, -3 + 4j], dtype=np.complex64)
    with BytesIO() as wire:
        transmit(wire, {"device": "cuda"})
        transmit(wire, {"count": 2}, {"H": field})
        wire.seek(0)
        assert receive(wire) == ({"device": "cuda"}, b"")
        metadata, payload = receive(wire)
        assert metadata == {"count": 2}
        with np.load(BytesIO(payload), allow_pickle=False) as frame:
            np.testing.assert_array_equal(frame["H"], field)
        assert receive(wire) == (None, None)


def packet(torch, tones=16):
    pos = torch.zeros((3, 64, 3), dtype=torch.float64)
    pos[..., 0] = torch.arange(64, dtype=torch.float64) * 0.049
    pos[1, 1::4, 0] += 0.001
    pos[2, 0::4, 1] -= 0.002
    query = torch.zeros((3, 2, 64, 27))
    query[..., 13] = query[..., 16] = 1
    return dict(
        tx=pos,
        delay_s=torch.full((3, 2, 64), 350e-9, dtype=torch.float64),
        query=query,
        env=torch.zeros((2, 30)),
        scene=torch.zeros((2, 24)),
        direct=torch.ones((3, 2, 64), dtype=torch.complex64),
        carrier_factor=torch.full((3, 2, 64), 8e-4 - 9e-4j),
        offsets=torch.linspace(-900_000, 900_000, tones, dtype=torch.float64),
    )


def test_phase_sign_and_unchanged_direct_field():
    torch = pytest.importorskip("torch")
    from pnwo_anchor_model import AnchoredOperator, green, observed_ports, phase_delay

    inp = packet(torch)
    f = torch.tensor([0.0, 1e6])
    assert phase_delay(f, torch.tensor([0.25e-6]))[0, 1] == pytest.approx(-1j, abs=1e-6)
    truth = green(inp)
    n = observed_ports(2, truth.device)
    seen = truth[0].index_select(1, n)
    model = AnchoredOperator("physics", width=8)
    torch.nn.init.constant_(model.update.scatter[-1].bias, 0.7)
    h = model(inp, seen)
    assert h.isfinite().all()
    torch.testing.assert_close(h, truth, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(h[0].index_select(1, n), seen, atol=0, rtol=0)


def test_action_truth_does_not_enter_prediction_or_cross_query_group():
    torch = pytest.importorskip("torch")
    from pnwo_anchor_model import AnchoredOperator, green, shared_control

    inp = packet(torch)
    imported = green(inp) * (1.3 + 0.4j)
    net = AnchoredOperator("physics", width=8).eval()
    torch.nn.init.constant_(net.update.scatter[-1].bias, 0.4)
    out = net(*shared_control(inp, imported, 2))
    fake = imported.clone()
    fake[1:] *= -13
    torch.testing.assert_close(net(*shared_control(inp, fake, 2)), out, atol=0, rtol=0)
    changed_group = {
        k: (
            v[[0, 2]]
            if k in ("tx", "query", "direct", "delay_s", "carrier_factor")
            else v
        )
        for k, v in inp.items()
    }
    ref = net(*shared_control(changed_group, fake[[0, 2]], 2))
    torch.testing.assert_close(ref[1], out[2], atol=5e-9, rtol=2e-6)


def test_gradients_and_neutral_initialization():
    torch = pytest.importorskip("torch")
    from pnwo_anchor_model import AnchoredOperator, green, shared_control
    from pnwo_anchor_train import objective, unseen_ports

    inp = packet(torch)
    original = green(inp)
    baseline = AnchoredOperator("kernel")(*shared_control(inp, original * 1.04, 2))
    for method in ("physics", "fourier"):
        net = AnchoredOperator(method, width=8)
        prediction = net(*shared_control(inp, original * 1.04, 2))
        torch.testing.assert_close(prediction, baseline, atol=0, rtol=0)
        target = original * 1.03
        loss = objective(prediction, target, unseen_ports(2, original.device), 0.5)
        loss.backward()
        grads = [x.grad for x in net.parameters() if x.grad is not None]
        assert all(g.isfinite().all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)


def test_rate_uses_one_conjugation_and_normalizes_over_tx():
    torch = pytest.importorskip("torch")
    from pnwo_anchor_train import rate

    z = torch.tensor([1.0 + 1j, 2 - 1j]) * 1e-4
    channel = z.reshape(1, 1, 2, 1)
    expected = torch.log2(1 + z.abs().square().sum() / 1e-8)
    torch.testing.assert_close(rate(channel, channel)[0], expected)


def test_endpoint_memo_invalidates_only_dynamic_exact_geometry():
    pytest.importorskip("scipy")
    from pnwo_anchor_live import EndpointVisibility

    calls = []

    def kernel(src, dst, actor):
        calls.append(len(src))
        return src[:, 0] + dst[:, 0] < actor["position_m"][0]

    buf = EndpointVisibility(kernel)
    tx = np.zeros((64, 3))
    tx[:, 0] = np.arange(64)
    dst = np.broadcast_to(
        np.array([[1, 0, 0], [2, 1, 0]])[:, None], (2, 64, 3)
    ).reshape(-1, 3)
    actor = dict(position_m=[6, 0, 0], rotation_matrix=np.eye(3))
    src = np.tile(tx, (2, 1))
    old = buf.blocked(src, dst, actor)
    assert len(calls) == 1 and calls[-1] == 128
    np.testing.assert_array_equal(buf.blocked(src, dst, actor), old)
    assert len(calls) == 1
    tx[5, 1] += 0.001
    buf.blocked(np.tile(tx, (2, 1)), dst, actor)
    assert calls[-1] == 2
    actor["position_m"] = [5, 0, 0]
    changed = buf.blocked(src, dst, actor)
    assert calls[-1] == 128 and np.any(changed != old)


def test_numpy_and_torch_anchor_forward_parity_on_real_group():
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from pnwo_anchor_kernels import allocate_measured, anchor_ports, arm_record, methods
    from pnwo_anchor_train import FEATURES, STUDY
    from pnwo_anchor_model import AnchoredOperator, shared_control

    path = STUDY / "pack/validation/route-04-frame-03.npz"
    if not path.exists():
        pytest.skip("requires local verified development pack")
    with np.load(path, allow_pickle=False) as d:
        t = torch.from_numpy(d["H"])
        packet = {k: torch.from_numpy(d[k]) for k in FEATURES}
        a = allocate_measured(arm_record(d, 0), anchor_ports(2), None)
        src = arm_record(d, 0)
        a["direct"] = src["direct"][..., None]
        y = []
        for i in range(3):
            q = arm_record(d, i)
            del q["total"]
            m, _ = methods(
                a,
                q,
                2,
                d["offsets"],
                np.broadcast_to(np.eye(4), (16, 4, 4)),
                np.eye(64),
                False,
            )
            y.append(m["physical_GP_sinc"])
    actual = AnchoredOperator("kernel")(*shared_control(packet, t, 2))
    np.testing.assert_allclose(actual.numpy(), np.stack(y), atol=2e-9, rtol=1e-5)
