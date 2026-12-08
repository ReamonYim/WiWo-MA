import hashlib
import shutil

import numpy as np
import pytest

from wiwo_ma.neural_sim.geometry import Visibility
from wiwo_ma.neural_sim.pilot import group_config, settings
from wiwo_ma.neural_sim_v2.field import EndpointFactors, ExactVisibility, WaveField
from wiwo_ma.neural_sim_v2.simulator import NWaveSimulator
from wiwo_ma.neural_sim_v2.town import compile_vehicle, Track
from wiwo_ma.neural_sim_v2.train import load_groups
from wiwo_ma.neural_sim_v2.visibility import CompiledVisibility, build_library
from wiwo_ma.platform.config import ROOT
from wiwo_ma.platform.physics import PhysicalWorld, BOX_FACES, box_vertices, constrained_target


@pytest.fixture()
def config():
    spec = settings(ROOT/"configs/neural_sim/pilot.json")
    return group_config(spec,"train",0,"sobol",np.full(9,.4))


def test_native_gate_refuses_frozen_engineering_labels():
    data = ROOT/"artifacts/neural_sim/pilot-image-v1-corrected.h5"
    if not data.is_file():
        pytest.skip("Frozen engineering HDF5 not distributed")
    with pytest.raises(ValueError,match="Native labels required"):
        load_groups(data)
    np.testing.assert_equal(hashlib.sha256(data.read_bytes()).hexdigest(),
                           "b2fe5da402564e558689632b1ce28f6c29ab0346dc1a7a00388239580bf19195")


def test_no_online_image_method_and_linear_adjoint_agrees(config,monkeypatch):
    def unexpected(*args,**kwargs):
        raise AssertionError("Online image path search is prohibited")
    monkeypatch.setattr("wiwo_ma.neural_sim.geometry.image_path",unexpected)
    model = WaveField(config,nodes=6)
    f = model.prepare(PhysicalWorld(config).state(),cache=False)
    matrix = np.random.default_rng(2).standard_normal((3,6,2,2))*(1+.1j)
    np.testing.assert_allclose(f.synthesize(matrix)-f.direct,f.design()@matrix.ravel(),atol=2e-17)
    assert f.profile["enumerated_reflection_paths"]==0


def test_factorized_virtual_source_transmits_correct_complex_frequency_and_polarization():
    tx = np.array([[[[1,1j],[0,0]]]])
    rx = np.array([[[[0,0],[2,3j]]]])
    f = EndpointFactors(tx,rx,np.ones((1,1)),np.ones((1,1)),np.zeros((1,1,2),complex),
                        np.array([[0,0,0]]),np.ones((1,1),bool),{})
    interaction = np.zeros((1,1,2,2),complex)
    interaction[0,0,1,0] = 1j
    np.testing.assert_array_equal(f.synthesize(interaction),[[[2j,-3j]]])


def test_dynamic_mesh_intersection_is_rechecked_on_static_cache_hit(config):
    wave = WaveField(config,nodes=2)
    identity = np.eye(3)
    pts,ends = np.array([[0.,0,1]]),np.array([[2.,0,1]])
    box = box_vertices([1,1,1])
    proof = dict(static_segments=0,dynamic_segments=0,reused_static_segments=0,
                 static_visibility_s=0.,dynamic_visibility_s=0.)
    v = ExactVisibility(wave.geometry)
    a = dict(id="x",rotation_matrix=identity,faces=BOX_FACES)
    clear = v.test(pts,ends,[dict(a,vertices=box+[1,3,1])],proof)
    blocked = v.test(pts,ends,[dict(a,vertices=box+[1,0,1])],proof)
    assert clear[0] and not blocked[0] and proof["reused_static_segments"]==1


def test_candidates_advance_independently_and_partial_output_uses_actual_final_state(config):
    engine = NWaveSimulator(nodes=3)
    origin = engine.reset(config)
    action = constrained_target(config,"bs0","panel0",[.001,0,0],[0,0,0])
    a,b = engine.batched_evaluate_actions(origin,[[],[action]],duration_s=.2)
    assert a[0].physical["timestamp"]==b[0].physical["timestamp"]==.2
    assert b[1]["H"].shape==(2,4,8,16)
    np.testing.assert_array_equal(b[1]["rx_valid"],[[True,True,False,False],[True,True,True,True]])
    assert np.linalg.norm(a[1]["H"]-b[1]["H"])>0
    p = engine.partial_observation(b[1],(0,0,0,0))
    assert "H" not in p and p["observed_H"]==b[1]["H"][0,0,0,0]
    assert p["observed_valid"]
    assert not engine.partial_observation(b[1],(0,3,0,0))["observed_valid"]
    assert origin.physical["timestamp"]==0


def test_compiled_visibility_matches_numpy_including_parallel_and_boundary_rays(tmp_path):
    if shutil.which("cc") is None:
        pytest.skip("C compiler unavailable")
    lib = tmp_path/"visibility.so"
    build_library(lib)
    rng = np.random.default_rng(43)
    triangles = rng.normal(size=(360,3,3))
    bvh = Visibility(triangles)
    fast = CompiledVisibility(bvh,lib)
    start = rng.normal(size=(300,3))*3
    end = rng.normal(size=(300,3))*3
    end[:50,0] = start[:50,0]
    end[50:100,1] = start[50:100,1]
    np.testing.assert_array_equal(fast.blocked(start,end),bvh.blocked(start,end))
    lone = CompiledVisibility(Visibility(np.array([[[1,0,0],[1,2,0],[1,0,2]]],float)),lib)
    np.testing.assert_array_equal(lone.blocked([[0,.5,.5],[1,.5,.5]],[[2,.5,.5],[0,.5,.5]]),[True,False])


def test_track_uses_csv_time_and_continuous_velocity(tmp_path):
    route = tmp_path/"track.csv"
    route.write_text("time_sec,x_b,y_b,z_b,vx_b,vy_b,vz_b\n"+
                     "\n".join(f"{12+t},{t},0,0,1,0,0" for t in [.0,.06,.24,.48,.86]))
    track = Track(route,.75)
    x,yaw,velocity,_ = track.pose(.5)
    np.testing.assert_allclose(x,[.5,0,.75],atol=1e-12)
    np.testing.assert_allclose(velocity,[1,0,0],atol=1e-12)
    np.testing.assert_allclose(yaw,0,atol=1e-12)


def test_compiled_vehicle_removes_static_lod_duplicates_and_freezes_receipt(tmp_path):
    if not (ROOT/"assets/town02/town2_strict_itu.xml").is_file():
        pytest.skip("External Town02 resources unavailable")
    # The platform validates scene XML ownership within the project.
    from tempfile import TemporaryDirectory
    from pathlib import Path
    with TemporaryDirectory(dir=ROOT/"artifacts",prefix="v2-vehicle-test-") as out:
        r = compile_vehicle(out)
        assert len(r["removed_static_lods"])==30
        assert len(r["parts"])==6
        assert sum(item["faces"] for item in r["parts"])==15803
        assert r["car"] not in (Path(out)/"town02-moving.xml").read_text()
