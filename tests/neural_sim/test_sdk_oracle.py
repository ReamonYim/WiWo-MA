"""Optional direct numeric comparison against the installed pinned SDK."""
import os

import numpy as np
import pytest

from wiwo_ma.neural_sim.operators import PhysicalOperators
from wiwo_ma.platform.config import ROOT, load
from wiwo_ma.platform.physics import PhysicalWorld


@pytest.mark.parametrize("mode",["los","reflection"])
def test_sdk_cpu_absolute_carrier_phase_and_polarization(mode):
    if not os.environ.get("WIWO_TEST_LLVM"):
        pytest.skip("Set WIWO_TEST_LLVM=1 and DRJIT_LIBLLVM_PATH to LLVM >=15")
    from wiwo_ma.neural_sim.oracle import SionnaCPUOracle
    config = load(ROOT/"configs/platform/reflector.json")
    config["actions"] = []
    config["actors"] = []
    config["radio"].update(tx_polarization="VH",rx_polarization="cross")
    config["rt"].update(max_depth=0 if mode=="los" else 1,los=mode=="los",
                        specular_reflection=mode=="reflection")
    state = PhysicalWorld(config).state()
    native,mask,evidence,_ = SionnaCPUOracle(config).solve(state)
    operator = PhysicalOperators(config)
    p = operator.prepare(state,maximum_order=1)
    expected = p.assemble(operator.bases(p).sum(axis=1))
    np.testing.assert_array_equal(mask,p.mask())
    assert evidence["path_buffer_size"]>0
    assert np.linalg.norm(expected)>0
    np.testing.assert_allclose(expected,native,rtol=1e-3,atol=3e-7)
