"""Regression for live Float32 endpoints entering a Float64 wave operator."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wiwo_ma.neural_sim.wave import rotations, unit

RESEARCH = Path(__file__).resolve().parents[2]/"scripts/research"
sys.path.insert(0,str(RESEARCH))
from nwt_accel_physics import wave_cpu  # noqa: E402
from nwt_accel_pipeline import Tensor  # noqa: E402


@pytest.fixture(scope="module")
def worker():
    python = Path(os.environ.get("WIWO_TEST_TORCH_PYTHON","/root/anaconda3/envs/pointnet_gpu/bin/python"))
    if not python.is_file():
        pytest.skip("Optional PyTorch tensor worker is unavailable")
    args = SimpleNamespace(torch_python=python,device=os.environ.get("WIWO_TEST_TENSOR_DEVICE","cpu"),
                           threads=1,chunk_rows=128)
    with Tensor(args) as tensor:
        assert tensor.info()["device"]==args.device
        yield tensor


@pytest.mark.parametrize("dtype",[np.float32,np.float64])
def test_wave_packet_and_batched_synthesis(worker,dtype):
    expected = np.zeros((2,2,4),np.complex128)
    payload = dict(shape=np.array(expected.shape),carrier=np.array(2.8e9),
                   offsets=np.array([-6e4,-3e4,0.,3e4],dtype=dtype),packet_count=np.array(3))
    rng = np.random.default_rng(19)
    for i,depth in enumerate((0,1,3)):
        legs = rng.uniform(-2,3,(4,depth+1,3)).astype(dtype)
        normals = unit(rng.normal(size=(4,depth,3))).astype(dtype)
        if depth:
            # Exercise both regular and degenerate TE basis selection.
            normals[0,0] = unit(legs[0,0].astype(np.float64))
        rods = rotations(rng.normal(size=(4,3)).astype(dtype))
        materials = np.tile([6.3,.12,.058,0.09],(4,depth,1)).astype(dtype)
        fields = dict(legs=legs,normals=normals,materials=materials,tx=rods,rx=rods[::-1].copy())
        raw = dict(**fields,carrier=payload["carrier"],offsets=payload["offsets"])
        reference = wave_cpu({"tx_pattern":"tr38901","rx_pattern":"iso"},
                             {key:np.asarray(val,dtype=np.float64) for key,val in raw.items()})
        result = worker("wave",**raw)["H"]
        assert result.dtype==np.complex128
        np.testing.assert_allclose(result,reference,rtol=4e-10,atol=1e-12)
        # Two states with one link contributed by multiple packets in each state.
        links = np.array([0,0,2,3])
        np.add.at(expected.reshape(4,4),links,reference)
        payload.update({f"{i}_{key}":value for key,value in dict(**fields,links=links).items()})
    start = worker.stats["wave-batch_calls"]
    result = worker("wave-batch",**payload)["H"]
    assert worker.stats["wave-batch_calls"]==start+1
    if worker.info()["device"].startswith("cuda"):
        assert worker.stats["wave-batch_h2d_bytes"]>0
        assert worker.stats["wave-batch_d2h_bytes"]==result.nbytes
    assert result.dtype==np.complex128
    np.testing.assert_allclose(result,expected,rtol=4e-10,atol=2e-12)
