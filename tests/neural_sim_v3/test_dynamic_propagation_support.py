"""Regress finite support generation, independent coefficients and blind guarding."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def research(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/research")
    )


def test_support_selection_respects_budget_and_can_add_new_chain():
    from pnwo_support_graph import CandidateGraph

    graph = CandidateGraph(None, None)
    graph.history = [{(99,)}] + [set() for _ in range(39)]
    graph.rows = [(0, (1, 3)), (0, (9,)), (1, (4, 6, 8))]
    selected, indices = graph.selected(np.array([3.0, 2.0, 1.0]), budget=1)
    assert indices == [0, 2]
    assert selected[0] == {(99,), (1, 3)}
    assert selected[1] == {(4, 6, 8)}
    assert graph.history[0] == {(99,)}


def test_birth_support_rejects_infinite_plane_hit_outside_finite_mesh():
    from pnwo_v2_geometry import stationary

    tri = np.array([[[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]]])
    normal = np.array([[[0.0, 0.0, 1.0]]])
    left = np.array([[0.2, 0.2, 1.0], [9.0, 9.0, 1.0]])
    right = left + np.array([1.0, 0.0, 0.0])
    chain, valid = stationary(left, right, tri, normal)
    np.testing.assert_array_equal(valid, [True, False])
    legs = np.diff(chain[0], axis=0)
    np.testing.assert_allclose(legs[0] * [1, 1, -1], legs[1])


def test_independent_oracle_uses_physics_amplitude_and_delay():
    from pnwo_support_oracle import physical_field, C

    key = ((0, 0, 0), (("actor", 0, 1),))
    physics = {key: dict(length=1.0, coeff=2.0 + 0j)}
    f = np.array([0.0, 2000.0])
    raw = physical_field(physics, {key}, f, (1, 1, 2))
    override = physical_field(physics, {key}, f, (1, 1, 2), {key: 10j})
    np.testing.assert_allclose(raw[0, 0], 2 * np.exp(-2j * np.pi * f / C))
    np.testing.assert_allclose(override, 1j * raw)
    assert not physical_field({}, {key}, f, (1, 1, 2)).any()


def test_boundary_capture_rejects_blind_source():
    from pnwo_support_capture import inputs

    p = dict(groups=[dict(id="v3-00-pre_entry", tick=100, split="blind")])
    with pytest.raises(ValueError, match="development"):
        inputs(p, 0)
    p["groups"][0]["split"] = "development"
    r, rays = inputs(p, 1)
    assert r["tick"] == 101 and rays == 200000
    assert p["groups"][0]["tick"] == 100


def test_shared_exact_endpoints_preserve_full64_complex_readout():
    from pnwo_support_graph import endpoints, synthesize

    class ClearGeometry:
        def clear(self, tx, rx, actor):
            return np.ones(len(tx), dtype=bool)

    tx = np.column_stack((np.arange(64) * 0.03, np.zeros(64), np.ones(64)))
    rx = np.column_stack((np.arange(40) * 0.13, np.full(40, 4.0), np.full(40, 1.5)))
    state = dict(
        tx_port_positions=tx,
        rx_port_positions=rx,
        tx_port_orientations_rad=np.zeros_like(tx),
        rx_port_orientations_rad=np.zeros_like(rx),
        actors=[{}],
    )
    move = tx.copy()
    move[4, 0] += 0.001
    poses = [state, dict(state, tx_port_positions=move)]
    _, _, _, _, pos = endpoints(poses)
    assert len(np.unique(pos)) == 65
    cfg = dict(
        radio=dict(
            carrier_hz=2.8e9,
            num_subcarriers=64,
            subcarrier_spacing_hz=30000,
            tx_pattern="tr38901",
            rx_pattern="tr38901",
            tx_polarization="V",
            rx_polarization="V",
        )
    )
    bank = dict(
        u=np.array([0]),
        tx=np.array([pos[1, 4]]),
        gain=np.array([4e-5 + 1e-5j]),
        length=np.array([5.5]),
    )
    dense, _ = synthesize(bank, pos, cfg, poses, ClearGeometry())
    compact, _ = synthesize(bank, pos, cfg, poses, ClearGeometry(), compact=True)
    assert dense.shape == (2, 40, 64, 64)
    np.testing.assert_array_equal(dense, compact[:, pos].transpose(1, 0, 2, 3))
    np.testing.assert_array_equal(dense[0, :, 5], dense[1, :, 5])
