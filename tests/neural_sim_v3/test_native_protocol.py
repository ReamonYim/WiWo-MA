import json
from pathlib import Path

import numpy as np
import pytest

from wiwo_ma.neural_sim_v2.town import TownWorld, Vehicle
from wiwo_ma.neural_sim_v3.analysis import Ray, diagnostic, match_paths, read_frame
from wiwo_ma.neural_sim_v3.native import initialize_cuda
from wiwo_ma.neural_sim_v3.protocol import (controlled_config, ma_actions, ma_branch,
                                            town_config, town_micro_actions)
from wiwo_ma.neural_sim_v3.vehicle import part_materials
from wiwo_ma.platform.config import ROOT
from wiwo_ma.platform.physics import PhysicalWorld


def test_cuda_admission_checks_devices_before_importing_sdk():
    with pytest.raises(RuntimeError, match="No mapped NVIDIA"):
        initialize_cuda({"device_nodes":[]})
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        initialize_cuda({"device_nodes":["/dev/nvidia0"], "nvidia_smi":{"returncode":9}})
    with pytest.raises(ValueError, match="exactly one device"):
        initialize_cuda({"device_nodes":["/dev/nvidia0"], "nvidia_smi":{"returncode":0},
                         "cuda_visible_devices":"0,1"})


def test_legal_micro_intervention_and_recovery_share_exact_context():
    cfg = controlled_config("ma",ROOT)
    actions = ma_actions(cfg)
    base,_ = ma_branch(cfg,"control",[])
    assert len(actions)==18
    for name,action in actions.items():
        state,mid = ma_branch(cfg,name,action)
        assert state["timestamp"]==base["timestamp"]==2.4
        np.testing.assert_array_equal(state["rx_port_positions"],base["rx_port_positions"])
        assert all(p["completed"] for p in state["mechanics"])
        if name=="restore":
            np.testing.assert_allclose(state["tx_port_positions"],base["tx_port_positions"],atol=1e-10)
            assert np.max(np.abs(mid["tx_port_positions"]-base["tx_port_positions"]))>.009
        if name=="x_plus_0.5mm":
            np.testing.assert_allclose(state["tx_port_positions"][:4,0]-base["tx_port_positions"][:4,0],.0005,atol=1e-9)
        if name=="yaw_plus_0.05deg":
            assert np.max(np.abs(state["tx_port_orientations_rad"]-base["tx_port_orientations_rad"]))>.00087


def test_match_uses_topology_geometry_and_preserves_multiplicity():
    def bounce(x,primitive):
        return Ray(((0,0,0),((1,"wall"),)),np.array([[0.,0,0],[x,1,0],[4,0,0]]), (primitive,))
    old = [bounce(1,5),bounce(2,9),bounce(3,7)]
    new = [bounce(2.01,9),bounce(1.01,6),bounce(3.9,4)]
    assert set(match_paths(old,new)[0])=={(0,1),(1,0)}
    assert match_paths([bounce(1,1),bounce(1,2)],[bounce(1,1),bounce(1,2)])==([],2)


def test_carrier_phase_not_added_twice_in_offline_diagnostic():
    frequency = 2.8e9
    offsets = np.array([-30e3,0,30e3])
    port = (0,0,0)
    light = 299792458.
    def ray(r):
        delay = r/light
        coefficient = np.exp(-2j*np.pi*frequency*delay)
        return Ray((port,()),np.array([[0.,0,0],[r,0,0]]),(),{port:(coefficient,delay)})
    def h(r):
        coefficient,delay = r.terms[port]
        return (coefficient*np.exp(-2j*np.pi*offsets*delay)).reshape(1,1,1,3)
    a,b = ray(4),ray(4.0005)
    result = diagnostic([a],[b],h(a),h(b),offsets,frequency)
    assert result["matched_spatial_rays"]==1
    assert result["physical_delta_nmse"]<1e-23


def test_analysis_rejects_non_native_label_source(tmp_path):
    (tmp_path/"receipt.json").write_text(json.dumps({"label_source":"image_reference"}))
    with pytest.raises(ValueError, match="Native original SDK path exports"):
        read_frame(tmp_path)


def test_town_carrier_bindings_and_same_time_dynamic_branches():
    folder = ROOT/"artifacts/neural_sim_v3/town-assets"
    if not (folder/"material-audit.json").exists():
        pytest.skip("Local external Town02 V3 overlay is unavailable")
    receipt = json.loads((folder/"vehicle-receipt.json").read_text())
    cfg = town_config(folder)
    vehicle = Vehicle(folder/"vehicle-receipt.json")
    carrier = cfg["radio"]["carrier_hz"]
    nominal = part_materials(receipt,carrier,"nominal")
    assert nominal["MI_NissanBodyWork2"]["itu_type"]=="metal"
    assert nominal["Glass"]["itu_type"]=="glass"
    assert all(row.get("itu_type")!="brick" for row in nominal.values())
    control = TownWorld(cfg,vehicle).advance_to(.45)
    for _,command in town_micro_actions(cfg):
        world = TownWorld(cfg,vehicle)
        world.submit_many([command])
        after = world.advance_to(.45)
        assert after["timestamp"]==control["timestamp"]
        np.testing.assert_array_equal(after["actors"][0]["vertices"],control["actors"][0]["vertices"])
        assert after["mechanics"][0]["completed"]


def test_smoke_config_preserves_dual_ports_and_reflection_only_scene(tmp_path):
    cfg = controlled_config("los",ROOT)
    state = PhysicalWorld(cfg).state()
    assert cfg["rt"]["max_depth"]==0
    assert not cfg["rt"]["specular_reflection"]
    assert state["tx_port_positions"].shape==(2,3)
    # A relative workspace path is required by the frozen native loader.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=ROOT/"artifacts") as folder:
        cfg = controlled_config("slab",Path(folder))
        assert cfg["rt"]["max_depth"]==1 and not cfg["rt"]["los"]
        assert "f 5 6 7" not in (Path(folder)/"slab.obj").read_text()
