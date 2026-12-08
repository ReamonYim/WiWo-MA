"""Control candidate independence, phase algebra and split sealing."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

RESEARCH = Path(__file__).resolve().parents[2] / "scripts/research"


@pytest.fixture(autouse=True)
def add_research(monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))


def test_same_band_regridding_preserves_cir_duplicate_rows():
    pytest.importorskip("scipy")
    from pnwo_cst_data import cir_at

    f = np.linspace(-900_000, 900_000, 95)
    table = dict(
        user=np.array([2, 2]),
        tx_port=np.array([12, 12]),
        delay_s=np.array([3e-7, 3e-7], np.float32),
        coefficient=np.array([1j, 2 - 1j], np.complex64),
    )
    got = cir_at([table], f)
    assert got.shape == (40, 64, 95)
    np.testing.assert_allclose(
        got[2, 12], 2 * np.exp(-2j * np.pi * float(table["delay_s"][0]) * f), rtol=1e-7
    )
    assert not np.any(got[0])


def test_density_dc_and_sst_phase():
    torch = pytest.importorskip("torch")
    from pnwo_cst_model import scattering_basis, shrink

    f = torch.tensor([-1e6, 0.0, 1e6], dtype=torch.float64)
    b = scattering_basis(f, 32)
    torch.testing.assert_close(b[:, 0], b[:, -1].conj())
    torch.testing.assert_close(b[:, 1], torch.ones(32, dtype=torch.complex128))
    z = torch.tensor([0.015j, 2 + 2j])
    g = shrink(z, torch.tensor(0.1))
    assert g[0] == 0
    assert abs(float(torch.angle(g[1])) - float(torch.angle(z[1]))) < 1e-6


def test_candidate_free_full_complex_field_accepts_heldout_offsets_and_ports():
    torch = pytest.importorskip("torch")
    from pnwo_cst_fit import operator_inputs
    from pnwo_cst_model import ChannelOperator, Design

    torch.manual_seed(6)
    spec = Design()
    model = ChannelOperator(spec).eval()
    inp = dict(
        env=torch.randn(4, 30),
        scene=torch.randn(4, 24),
        temporal=torch.zeros(8),
        query=torch.randn(3, 4, 8, 27),
        direct=torch.ones((3, 4, 8), dtype=torch.complex64),
        carrier_factor=torch.ones((3, 4, 8), dtype=torch.complex64),
        delay_s=torch.full((3, 4, 8), 1.2e-7, dtype=torch.float64),
    )
    grid = torch.linspace(-960e3, 930e3, 64, dtype=torch.float64)
    whole, _ = model(operator_inputs(inp, spec), grid)
    sample, _ = model(operator_inputs(inp, spec, tx=slice(0, None, 2)), grid[::3])
    assert (
        whole.shape == (3, 4, 8, 64) and whole.is_complex() and whole.isfinite().all()
    )
    torch.testing.assert_close(sample, whole[:, :, ::2, ::3], atol=3e-7, rtol=1e-5)
    got, _ = model(
        operator_inputs(inp, spec),
        torch.linspace(grid[0], grid[-1], 95, dtype=torch.float64),
    )
    torch.testing.assert_close(
        got[..., [0, -1]], whole[..., [0, -1]], atol=3e-7, rtol=1e-5
    )


def test_holdout_rejection_happens_before_payload_open(tmp_path):
    torch = pytest.importorskip("torch")
    from pnwo_cst_fit import open_fold

    test = tmp_path / "test"
    test.mkdir()
    f = tmp_path / "frozen.json"
    f.write_text("{}")
    (test / "manifest.json").write_text(
        json.dumps(
            dict(
                split="test",
                freeze_sha256=sha256(b"other").hexdigest(),
                paths={"nonexistent": "x"},
            )
        )
    )
    for freeze in (None, f):
        with pytest.raises(ValueError, match="matching evaluation lock"):
            open_fold(tmp_path, "test", torch.device("cpu"), freeze)


def test_temporal_mask_vetoes_birth_and_shadow_and_preserves_routes():
    torch = pytest.importorskip("torch")
    from pnwo_cst_fit import temporal_loss
    from pnwo_cst_model import Design

    yes = torch.ones((1, 1, 3), dtype=torch.bool)
    no = ~yes
    y = torch.zeros((1, 1, 3, 2), dtype=torch.complex64)
    first = dict(flags=yes, known=yes, active=no, y=y, pred=y)
    second = dict(
        flags=torch.tensor([[[True, True, False]]]),
        known=yes,
        active=torch.tensor([[[False, True, False]]]),
        y=y,
        pred=torch.tensor([[[[0j, 0j], [2j, 2j], [3j, 3j]]]]),
    )
    prev = dict(route="one", timestamp=0.1)
    now = dict(route="one", timestamp=0.3)
    error, keep = temporal_loss(first, second, prev, now, no, Design(), 1e-6)
    assert error == 0 and keep == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="trajectory boundary"):
        temporal_loss(first, second, prev, dict(now, route="two"), no, Design(), 1e-6)
