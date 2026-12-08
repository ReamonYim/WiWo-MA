from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/research"))

from dcn2_bench import bench_site  # noqa: E402
from dcn2_mechanics import CertifiedWorld,packet_rows  # noqa: E402
from dcn3_bench import action  # noqa: E402
from dcn3_clock import ContinuousWorld  # noqa: E402
from wiwo_ma.platform.storage import encode  # noqa: E402


def test_scheduled_moving_and_quiet_ticks_match():
    cfg,car,_=bench_site()
    ref=CertifiedWorld(cfg,car)
    fast=ContinuousWorld(cfg,car)
    for i in range(91):
        t=(i+1)*cfg["timing"]["mechanics_dt_s"]
        cmd=action(cfg,0,i-10) if i>=10 else []
        x=ref.apply(cmd,t)
        y=fast.apply(cmd,t,packet=True)
        assert encode(ref.snapshot())==encode(fast.snapshot())
        np.testing.assert_array_equal(y,packet_rows([x])[0])
    assert fast.quiet_ticks>5


def test_quiet_preview_rolls_back_an_actor_collision():
    cfg,car,_=bench_site()
    w=ContinuousWorld(cfg,car)
    ori=w.vehicle.track
    center=w.state()["positions"][0]
    old=w.snapshot()

    class SyntheticCollision:
        def pose(self,t):
            if t<.009:
                return ori.pose(t)
            return center,[0.,0.,0.],np.zeros(3),np.zeros(3)

    w.vehicle.track=SyntheticCollision()
    with pytest.raises(ValueError,match="collision"):
        w.apply([],cfg["timing"]["mechanics_dt_s"],packet=True)
    assert encode(w.snapshot())==encode(old)
