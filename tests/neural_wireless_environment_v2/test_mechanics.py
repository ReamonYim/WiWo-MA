"""Exact preflight reuse and fallback regression on the platform actuator stack."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/research"))

from dcn2_bench import bank,bench_site  # noqa: E402
from dcn2_mechanics import CertifiedWorld,packet_rows  # noqa: E402
from pnwo_cir_mechanics import SharedWorld  # noqa: E402
from wiwo_ma.platform.storage import encode  # noqa: E402


@pytest.fixture(scope="module")
def worlds():
    cfg,car,_=bench_site()
    return cfg,SharedWorld(cfg,car),CertifiedWorld(cfg,car)


@pytest.mark.parametrize("t,end",[(4.5,4.9),(4.51,4.91),(4.5,4.51)])
def test_identical_motion_state_and_resume(worlds,t,end):
    cfg,original,fast=worlds
    for w in (original,fast):
        w.advance_to(t)
    snap=original.snapshot()
    assert encode(snap)==encode(fast.snapshot())
    b=list(bank(cfg,2))
    for cmd in b:
        original.restore(snap)
        fast.restore(snap)
        original.submit_many(cmd)
        state=original.advance_to(end)
        optimized=fast.apply(cmd,end)
        assert encode(state)==encode(optimized)
        assert encode(original.snapshot())==encode(fast.snapshot())
        np.testing.assert_array_equal(packet_rows([state]),packet_rows([optimized]))
    # Allow subsequent test cases to start from time zero again.
    for w in (original,fast):
        fresh=type(w)(cfg,w.vehicle)
        w.restore(fresh.snapshot())


def test_collision_fallback_is_exact(worlds):
    _,origin,fast=worlds
    for w in (origin,fast):
        state=w.state()
        state["positions"][1]=state["positions"][0]
        with pytest.raises(ValueError,match="collision"):
            w._check(state)


def test_continuous_velocity_acceleration_and_wire_equivalence(worlds):
    cfg,ref,fast=worlds
    snap=ref.snapshot()
    dt=cfg["timing"]["mechanics_dt_s"]
    for w in (ref,fast):
        w.restore(snap)
    actions=list(bank(cfg,12))
    prior=None
    for i in range(48):
        cmd=actions[i//12] if i%12==0 else []
        if cmd:
            ref.submit_many(cmd)
        y=ref.advance_to((i+1)*dt)
        x=fast.apply(cmd,(i+1)*dt)
        np.testing.assert_array_equal(y["velocities"],x["velocities"])
        np.testing.assert_array_equal(y["angular_velocities"],x["angular_velocities"])
        if prior is not None:
            for name in ("velocities","angular_velocities"):
                np.testing.assert_array_equal((y[name]-prior[0][name])/dt,
                                              (x[name]-prior[1][name])/dt)
        assert encode(ref.snapshot())==encode(fast.snapshot())
        previous=fast._lightweight if hasattr(fast,"_lightweight") else False
        fast._lightweight=True
        try:
            np.testing.assert_array_equal(fast.endpoint_packet(fast.state()),packet_rows([y])[0])
        finally:
            fast._lightweight=previous
        prior=y,x
    for w in (ref,fast):
        w.restore(snap)
