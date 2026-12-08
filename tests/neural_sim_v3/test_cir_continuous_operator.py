"""Check sparse physical port maps and exact fast-path mechanics."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def research(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/research")
    )


def test_sparse_port_map_does_not_move_hardware():
    from pnwo_cir_capture import compact
    from pnwo_dynamic_corpus import ASSETS, DynamicScenes
    from wiwo_ma.platform.physics import PhysicalWorld
    from wiwo_ma.platform.polarized_paths import tx_spatial_map

    cfg = DynamicScenes(ASSETS, "full64").base
    state = PhysicalWorld(cfg).state()
    for n in (1, 2, 4):
        reduced, vertex, chosen = compact(cfg, state, n)
        np.testing.assert_array_equal(
            vertex["tx_port_positions"], state["tx_port_positions"][chosen]
        )
        np.testing.assert_array_equal(
            vertex["tx_port_orientations_rad"],
            state["tx_port_orientations_rad"][chosen],
        )
        np.testing.assert_array_equal(
            vertex["tx_port_map"][:, :3], tx_spatial_map(reduced)
        )
        np.testing.assert_array_equal(
            vertex["rx_port_positions"], state["rx_port_positions"]
        )
        assert len(chosen) == 16 * n


def test_quiet_controller_matches_original_before_and_after_active_motion():
    from pnwo_cir_mechanics import QuietController
    from wiwo_ma.mechanics import MechanicalController

    standard = MechanicalController(
        {"mechanics": {"model": "acceleration"}}, [0, 0, 2], [0, 0, 0]
    )
    optimized = QuietController(
        {"mechanics": {"model": "acceleration"}}, [0, 0, 2], [0, 0, 0]
    )
    for i in range(1, 80):
        if i == 20:
            request = {
                "type": "target_pose",
                "position": [0.001, 0, 2],
                "orientation_deg": [0, 0, 2],
            }
            standard.command(request)
            optimized.command(request)
        baseline = standard.advance(0.01, timestamp_end=i * 0.01)
        fast = optimized.advance(0.01, timestamp_end=i * 0.01)
        for k, value in vars(baseline).items():
            np.testing.assert_array_equal(getattr(fast, k), value)


def test_oracle_preserves_multiplicity_and_rejects_far_identity():
    from pnwo_cir_oracle import match

    vertex = np.zeros((1, 3))

    def term(delay):
        return delay, 1j, vertex, np.zeros(3)

    old = [term(100e-9), term(105e-9), term(105e-9)]
    new = [term(100.02e-9), term(105.02e-9), term(111e-9)]
    pairs, deaths, births = match(old, new)
    assert len(pairs) == 2
    assert len(deaths) == 1 and len(births) == 1
    assert births == [2]


def test_green_propagation_retains_original_carrier_reference():
    torch = pytest.importorskip("torch")
    from pnwo_cir_operator import C, FC, physical_wave

    dt = torch.tensor([[0.0005]], dtype=torch.float64)
    tau = torch.tensor([[1.5e-8]], dtype=torch.float64)
    coef = torch.tensor([[2e-5 + 3e-5j]], dtype=torch.complex64)
    f = torch.tensor([-960000.0, 0.0, 930000.0], dtype=torch.float64)
    got = physical_wave(coef, tau, dt, 1.0, 1.0, f).numpy()
    delta = dt.numpy()[..., None]
    delay = tau.numpy()[..., None]
    want = (
        coef.numpy()[..., None]
        * (delay * C / (delay * C + delta))
        * np.exp(-2j * np.pi * (FC * delta / C + (delay + delta / C) * f.numpy()))
    )
    np.testing.assert_allclose(got, want, rtol=2e-7, atol=1e-12)
