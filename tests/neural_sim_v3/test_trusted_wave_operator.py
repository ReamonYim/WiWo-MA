import numpy as np
import pytest

from wiwo_ma.platform.config import ROOT


@pytest.fixture(autouse=True)
def research_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/research"))


def test_signed_identity_attribution_keeps_every_native_slot():
    from pnwo_trusted_reference import decomposition, summary

    key = ((0, 0, 0), (("wall", 20, 1),))
    removed = ((0, 0, 0), (("wall", 21, 1),))
    added = ((0, 0, 0), (("wall", 22, 1),))
    point = np.zeros((1, 3))
    source, target = np.zeros(3), np.ones(3)
    base = (point, 1e-8, 1 + 0j, source, target)
    lost = (point, 1e-8, 0.4j, source, target)
    gained = (point, 1e-8, 0.6 + 0j, source, target)
    left, right = {key: [base, base], removed: [lost]}, {key: [base], added: [gained]}
    offsets = np.array([0])
    shape = (1, 1, 1, 1)
    fields, counts, _ = decomposition(
        left,
        right,
        {key: [True, True], removed: [False]},
        {key: [True], added: [True]},
        offsets,
        shape,
    )
    ab = np.array([[[[1.6 + 0j]]]]) - np.array([[[[2 + 0.4j]]]])
    proof = summary(fields, ab, np.array([[[[2 + 0.4j]]]]))
    assert proof["coherent_reconstruction_error_fraction"] < 1e-30
    assert abs(proof["structural"]["signed_cross_and_roundoff"]) > 0.1
    assert counts["same_identity_changed_count"] == 1
    assert counts["same_identity_extra_slots/finite_record_supported"] == 1
    assert (
        counts["lost_identity/unresolved"]
        == counts["new_identity/finite_record_supported"]
        == 1
    )


def test_coherent_renderer_keeps_measured_ports_and_applies_extra_physical_delay():
    from pnwo_spatial_transport import render
    from wiwo_ma.neural_sim.wave import propagation

    base = np.zeros((1, 1, 2, 4), complex)
    base[0, 0, 0] = 0.2 + 0.1j
    start = np.array([12.0, 13.0])
    extra = np.array([0.001, -0.002])
    carrier = 2.8e9
    offsets = 30e3 * np.arange(4)
    coeff = np.array([1 + 2j, -0.5 - 1j])
    fields = dict(
        base=base,
        row=np.array([1, 1]),
        coeff=coeff,
        length=start,
        carrier=carrier,
        offsets=offsets,
    )
    measured = render(fields, delay=extra)
    np.testing.assert_array_equal(measured[0, 0, 0], base[0, 0, 0])
    exact = (coeff[:, None] * propagation(start + extra, carrier, offsets)).sum(0)
    np.testing.assert_allclose(measured[0, 0, 1], exact, rtol=2e-12, atol=1e-14)
