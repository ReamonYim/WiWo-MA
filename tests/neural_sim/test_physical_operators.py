import numpy as np
import pytest
from scipy.constants import c

from wiwo_ma.neural_sim.geometry import Surface, Visibility, image_path, segment_hits
from wiwo_ma.neural_sim.model import ChannelModel, pack
from wiwo_ma.neural_sim.operators import PhysicalOperators
from wiwo_ma.neural_sim.pilot import action_set, branch_states, group_config, settings
from wiwo_ma.neural_sim.simulator import NeuralSimulator
from wiwo_ma.neural_sim.wave import field, propagation, slab
from wiwo_ma.platform.config import ROOT
from wiwo_ma.platform.physics import PhysicalWorld


def test_absolute_phase_applied_once_and_mm_phase_is_not_rounded_away():
    fc = 3.5e9
    offsets = np.array([-2e6,0.,2e6])
    H = propagation([5.,5.001],fc,offsets)
    np.testing.assert_allclose(np.angle(H[1]*H[0].conj()), -2*np.pi*.001*(fc+offsets)/c)
    np.testing.assert_allclose(abs(H[0]),c/(4*np.pi*fc*5))
    assert abs((H[0]-H[0]).sum())==0


def test_layer_slab_matches_vacuum_no_reflection_and_zero_thickness_limit():
    te,tm = slab(.6,1,0,.1,2.8e9)
    np.testing.assert_allclose([te,tm],0,atol=1e-14)
    te,tm = slab(.6,5,.08,0,2.8e9)
    np.testing.assert_array_equal([te,tm],0)
    te,tm = slab(1.,5,.08,.12,2.8e9)
    np.testing.assert_allclose(te,-tm)


def test_orthogonal_polarization_and_boresight_pattern():
    direction = np.array([[1.,0.,0.]])
    identity = np.eye(3)[None]
    vertical = field("iso","VH",np.array([0]),identity,direction)
    horizontal = field("iso","VH",np.array([1]),identity,-direction)
    assert abs(np.sum(vertical*horizontal))<1e-12
    boresight = field("tr38901","V",np.array([0]),identity,direction)
    back = field("tr38901","V",np.array([0]),identity,-direction)
    assert np.linalg.norm(boresight)/np.linalg.norm(back)==pytest.approx(10**1.5)


def test_finite_image_source_and_bvh_visibility_not_infinite_wall():
    triangles = np.array([[[0,-2,0],[0,2,0],[0,2,4]],[[0,-2,0],[0,2,4],[0,-2,4]]],float)
    wall = Surface(triangles,np.array([1.,0.,0.]),np.array([5.,.05,.1,0.]))
    tx = np.array([[1.,-1,2],[1,6,2]])
    rx = np.array([[1.,1,2],[1,7,2]])
    chain,mask = image_path(tx,rx,[wall])
    np.testing.assert_array_equal(mask,[True,False])
    np.testing.assert_allclose(chain[1][0],[0,0,2])
    visibility = Visibility(triangles,leaf_size=1)
    opposite = -tx
    opposite[:,1:] = tx[:,1:]
    np.testing.assert_array_equal(visibility.blocked(tx,opposite),[True,False])
    np.testing.assert_array_equal(segment_hits(tx,chain[1],triangles),[False,False])


@pytest.fixture
def config():
    spec = settings(ROOT/"configs/neural_sim/pilot.json")
    return group_config(spec,"train",0,"sobol",np.full(9,.4))


def test_same_time_action_groups_leave_actor_and_rx_unchanged(config):
    actions = action_set(config,"test_action",0)
    states = [p for p,_ in branch_states(config,actions,.8)]
    p = states[0]
    for other in states[1:]:
        assert other["timestamp"]==p["timestamp"]
        np.testing.assert_array_equal(other["actors"][0]["vertices"],p["actors"][0]["vertices"])
        np.testing.assert_array_equal(other["rx_port_positions"],p["rx_port_positions"])
    assert np.linalg.norm(states[1]["positions"][0]-p["positions"][0])>.002


def test_asymmetric_rx_masks_continuation_and_unseen_legal_action(config):
    simulator = NeuralSimulator()
    initial = simulator.reset(config)
    actions = action_set(config,"test_joint",0)
    pair = simulator.evaluate_actions(initial,[actions[0],actions[-1]],duration_s=.8)
    free, control = pair[0]
    command, changed = pair[1]
    assert free.physical["timestamp"]==command.physical["timestamp"]==.8
    assert initial.physical["timestamp"]==0.
    assert control["H"].shape==(2,4,8,16)
    np.testing.assert_array_equal(control["rx_valid"],[[1,1,0,0],[1,1,1,1]])
    assert np.count_nonzero(control["H"][0,2:])==0
    assert np.linalg.norm(control["H"]-changed["H"])>0
    state = simulator.step(command,duration_s=.2)
    assert state.physical["timestamp"]==1.
    filtered = simulator.evaluate_actions(initial,[[]],duration_s=.8,port_selection=(0,0,0))
    assert set(filtered[0][1])=={"observed_H","physical_timestamp","timing_seconds","uncertainty"}


def test_neural_weight_changes_complex_result_through_wave_basis_and_roundtrips(config,tmp_path):
    operator = PhysicalOperators(config)
    p = operator.prepare(PhysicalWorld(config).state())
    values = pack([p],[operator.bases(p)])
    network = ChannelModel("ac_nes",p.features.shape[-1]+p.interactions.shape[-1],16,width=8)
    first = network.forward(values)[0]
    network.network.biases[-1][1] += .2
    second = network.forward(values)[0]
    expected = .2j*np.sum(values["basis"]*(values["orders"]>=2)[...,None],axis=-2)
    assert np.linalg.norm(expected)>0
    np.testing.assert_allclose(second-first,expected,atol=1e-12)
    checkpoint = tmp_path/"model.npz"
    network.save(checkpoint,{"dataset":"test"})
    restored,metadata = ChannelModel.load(checkpoint)
    np.testing.assert_array_equal(restored.forward(values)[0],second)
    assert metadata=={"dataset":"test"}


def test_actor_observation_updates_los_without_touching_ports(config):
    simulator = NeuralSimulator()
    state = simulator.reset(config)
    tx = state.physical["tx_port_positions"][0]
    rx = state.physical["rx_port_positions"][0]
    halfway = (tx+rx)/2
    first = simulator.predict_channel(state,actor_update={
        "blocker":{"position_m":[2,9,1.2],"rotation_matrix":np.eye(3)}})
    second = simulator.predict_channel(state,actor_update={
        "blocker":{"position_m":halfway,"rotation_matrix":np.eye(3)}})
    restored = simulator.predict_channel(state,actor_update={
        "blocker":{"position_m":[2,9,1.2],"rotation_matrix":np.eye(3)}})
    assert first["geometric_LOS"][0,0,0]
    assert not second["geometric_LOS"][0,0,0]
    assert restored["geometric_LOS"][0,0,0]
    np.testing.assert_array_equal(first["H"],restored["H"])
    np.testing.assert_array_equal(state.physical["tx_port_positions"][0],tx)


def test_restore_final_pose_recovers_complex_channel_with_frozen_environment(config):
    config["actors"] = []
    for user in config["users"]:
        user["trajectory"] = []
    simulator = NeuralSimulator()
    start = simulator.reset(config)
    changed = simulator.step(start,action_set(config,"test_joint",0)[-1],duration_s=.8)
    reverse = [dict(type="target_pose",bs_id="bs0",panel_id=p["id"],
                    position_m=p["position_m"],orientation_deg=p["orientation_deg"])
               for p in config["base_stations"][0]["panels"]]
    restored = simulator.step(changed,reverse,duration_s=.8)
    assert restored.physical["timestamp"]==1.6
    np.testing.assert_array_equal(restored.physical["tx_port_positions"],start.physical["tx_port_positions"])
    before = simulator.predict_channel(start)["H"]
    during = simulator.predict_channel(changed)["H"]
    after = simulator.predict_channel(restored)["H"]
    assert np.linalg.norm(during-before)>0
    np.testing.assert_allclose(after,before,atol=1e-14,rtol=1e-12)
