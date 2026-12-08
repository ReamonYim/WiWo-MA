from types import SimpleNamespace

import numpy as np
import pytest

from wiwo_ma.platform.config import ROOT


@pytest.fixture(autouse=True)
def research_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/research"))


def test_composition_inserts_only_current_actor_surface():
    from pnwo_local_modes import compose_actor

    scene = SimpleNamespace(
        mesh=SimpleNamespace(static_count=10),
        planes=[(np.zeros(3), None, i) for i in (1, 2, 11)],
    )
    new = compose_actor({(0,), (0, 1)}, {(2,), (1, 2)}, scene, np.zeros(3))
    assert new == {(2, 0), (0, 2), (2, 0, 1), (0, 2, 1), (0, 1, 2)}


def test_local_discovery_reuses_static_routes_after_actor_change(monkeypatch):
    import pnwo_local_modes as local

    calls = {"static": 0, "dynamic": []}

    class Scene:
        def __init__(self, mesh, actor):
            self.planes = []
            self.actor = actor

        def discover(self, base, rx, rays, radius, nested=False):
            calls["static"] += 1
            self.planes = [(None, None, 13)]
            return [{(0,)}]

        def register(self, ids):
            np.testing.assert_array_equal(ids, [13])
            return np.array([0])

        def discover_actor(self, base, rx, r, aims, modes):
            position = self.actor["position_m"][0]
            calls["dynamic"].append(position)
            modes[0].add((position,))

    monkeypatch.setattr(local, "Scene", Scene)
    discover = local.LocalModes(object(), compose=False)

    def state(position):
        return {
            "actors": [
                {"position_m": [position, 0, 0], "rotation_matrix": np.eye(3).tolist()}
            ]
        }

    base, rx = np.zeros(3), np.zeros((1, 3))
    _, a, _ = discover(state(1), base, rx, 32, 2.0, 12, False)
    _, b, _ = discover(state(2), base, rx, 32, 2.0, 12, False)
    _, c, hit = discover(state(2), base, rx, 32, 2.0, 12, False)
    assert calls == {"static": 1, "dynamic": [1, 2]}
    assert a == [{(0,), (1,)}]
    assert b == c == [{(0,), (2,)}] and hit


def test_shared_angular_operands_preserve_physical_csi():
    from pnwo_spatial_transport import render, transport
    from pnwo_v2_geometry import angular_operands

    cfg = {
        "radio": {
            "carrier_hz": 2.8e9,
            "tx_pattern": "iso",
            "rx_pattern": "iso",
            "tx_polarization": "V",
            "rx_polarization": "V",
        }
    }
    tx = np.array([[0, 0, 0.0], [0.03, 0, 0], [0.06, 0, 0], [0.09, 0, 0]])
    rx = np.array([[2.0, 0, 0]])
    chain = np.array([[tx[0], [1.0, 3.0, 0], [2.0, 3.0, 0], rx[0]]])
    angles = dict(
        tx_port_orientations_rad=np.zeros((4, 3)),
        rx_port_orientations_rad=np.zeros((1, 3)),
    )
    states = [
        dict(tx_port_positions=tx, rx_port_positions=rx, actors=[], **angles)
        for _ in range(3)
    ]
    normal = np.array([[[0, 1.0, 0], [0, 1.0, 0]]])
    material = np.array([[[4.0, 0.1, 0.1, 0.0], [4.0, 0.1, 0.1, 0.0]]])
    operand = angular_operands(
        chain, normal, material, np.eye(3)[None], np.eye(3)[None], cfg
    )
    packet = {f"o2_{k}": v for k, v in operand.items()}
    packet.update(
        o2_link=np.array([0]),
        o2_surface_ids=np.array([[0, 1]]),
        o2_vertices=chain[:, 1:-1],
        o2_actor=np.array([False]),
        carrier=np.array(2.8e9),
        dims=np.array([1, 1]),
        inverse=np.zeros((3, 1), int),
        offsets=30e3 * np.arange(64),
    )
    panels = np.array([[0, 1, 2, 3]])
    sampled = np.array([[0]])
    dense = transport(cfg, states, packet, panels, sampled)
    shared = transport(cfg, states, packet, panels, sampled, share_operands=True)
    assert int(dense["operand_evaluations"]) == 9
    assert int(shared["operand_evaluations"]) == 3
    np.testing.assert_allclose(render(shared), render(dense), atol=2e-15, rtol=2e-12)
