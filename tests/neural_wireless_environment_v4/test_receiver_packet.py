"""Moving receiver packets stay byte-identical to the unmodified integrator."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/research"))

from dcn2_bench import bench_site  # noqa: E402
from dcn2_mechanics import CertifiedWorld  # noqa: E402
from dcn3_bench import action  # noqa: E402
from dcn4_mechanics import MobilityWorld  # noqa: E402
from wiwo_ma.platform.config import validate  # noqa: E402
from wiwo_ma.platform.storage import encode  # noqa: E402


def test_partial_receiver_reuse_is_exact():
    cfg, car, _ = bench_site()
    user = cfg["users"][0]
    first = np.array(user["position_m"])
    last = first+np.array([.02,.04,0.])
    user["trajectory"] = [dict(time_s=0., position_m=first.tolist(), orientation_deg=user["orientation_deg"]),
                          dict(time_s=cfg["timing"]["duration_s"], position_m=last.tolist(),
                               orientation_deg=user["orientation_deg"])]
    cfg = validate(cfg)
    old, new = CertifiedWorld(cfg, car), MobilityWorld(cfg, car)
    old.advance_to(2.)
    new.advance_to(2.)
    prior = None
    moving_ticks = 0
    for i in range(31):
        cmd = action(cfg, 2, i)
        end = (201+i)*.01
        a = old.apply(cmd, end, packet=True)
        b = new.apply(cmd, end, packet=True)
        np.testing.assert_array_equal(a, b)
        assert encode(old.snapshot())==encode(new.snapshot())
        if prior is not None:
            moving_ticks += int(not np.array_equal(b[384:387], prior[384:387]))
            np.testing.assert_array_equal(b[387:504],prior[387:504])
        prior = b
    assert moving_ticks > 0
