"""Branchable mechanical rollout and channel queries for downstream planners."""
from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter
import hashlib
import json

import numpy as np

from wiwo_ma.platform.config import fingerprint, frequency_offsets, validate
from wiwo_ma.platform.physics import PhysicalWorld, BOX_FACES, box_vertices

from .model import ChannelModel, pack
from .operators import PhysicalOperators


@dataclass(frozen=True)
class SimulationState:
    configuration: str
    snapshot: dict
    physical: dict
    owner: object = field(repr=False,compare=False,default=None)


def compatibility(config):
    """Allow new positions, port counts and trajectories in the same RF domain."""
    keys = ("carrier_hz","tx_pattern","rx_pattern","tx_polarization","rx_polarization")
    context = dict(scene=config["scene"], radio={k:config["radio"][k] for k in keys},
                   mechanisms={k:config["rt"][k] for k in ("los","specular_reflection",
                      "diffuse_reflection","refraction","diffraction","max_depth")})
    return hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest()


class NeuralSimulator:
    def __init__(self,checkpoint=None,*,candidates=6,interactions=4):
        self.candidates = candidates
        self.interactions = interactions
        self.model,self.metadata = (None,{}) if checkpoint is None else ChannelModel.load(checkpoint)

    def reset(self,configuration):
        config = validate(deepcopy(configuration))
        world = PhysicalWorld(config)
        operators = PhysicalOperators(config,self.candidates,self.interactions)
        self.config, self.world, self.operators = config, world, operators
        self.identity = fingerprint(config)
        self._owner = object()
        return self._state()

    def _state(self):
        return SimulationState(self.identity,self.world.snapshot(),self.world.state(),self._owner)

    def _check_state(self,state):
        if state.owner is not self._owner or state.configuration!=self.identity:
            raise ValueError("State does not belong to this simulator reset")

    def _observed_geometry(self,physical,observations):
        if observations is None:
            return physical
        settings = {a["id"]:a for a in self.config["actors"]}
        actors = {a["id"]:a for a in physical["actors"]}
        for name,obs in observations.items():
            if name not in settings:
                raise ValueError(f"Unconfigured actor {name}")
            actor = dict(actors[name])
            position = np.asarray(obs["position_m"],float)
            orientation = np.asarray(obs["rotation_matrix"],float)
            velocity = np.asarray(obs.get("velocity_m_s",actor["velocity_m_s"]),float)
            if (position.shape!=(3,) or velocity.shape!=(3,) or orientation.shape!=(3,3)
                    or not np.isfinite(position).all() or not np.isfinite(velocity).all()
                    or not np.allclose(orientation.T@orientation,np.eye(3),atol=1e-7)
                    or not np.isclose(np.linalg.det(orientation),1.,atol=1e-7)):
                raise ValueError("Actor observation requires a finite SE(3) pose and velocity")
            actor.update(position_m=position,rotation_matrix=orientation,velocity_m_s=velocity,
                         vertices=box_vertices(actor["size_m"])@orientation.T+position,faces=BOX_FACES.copy())
            actors[name] = actor
        result = dict(physical,actors=list(actors.values()))
        self.world._check(result)
        return result

    def step(self,state,action=None,*,duration_s,actor_update=None):
        """Advance configured motion and optionally correct final observed actor poses.

        Observations certify endpoint clearance only. In-interval clearance uses
        configured trajectories, so update them before planning against new motion.
        """
        self._check_state(state)
        if not np.isfinite(duration_s) or duration_s<=0:
            raise ValueError("Positive mechanical-grid duration required")
        self.world.restore(state.snapshot)
        if action:
            self.world.submit_many([action] if isinstance(action,dict) else action)
        self.world.advance_to(self.world.time+duration_s)
        successor = self._state()
        if actor_update is None:
            return successor
        corrected = self._observed_geometry(successor.physical,actor_update)
        return SimulationState(self.identity,successor.snapshot,corrected,self._owner)

    def predict_channel(self,state,frequency_grid=None,*,actor_update=None):
        self._check_state(state)
        total = perf_counter()
        physical = self._observed_geometry(state.physical,actor_update)
        model = self.model
        kind = "physical" if model is None else model.kind
        prepared = self.operators.prepare(physical,maximum_order=2 if kind!="physical" else 1,
                   material=kind!="no_material",rotation=kind!="no_rotation")
        offsets = frequency_offsets(self.config) if frequency_grid is None else np.asarray(frequency_grid,float)
        if model and model.network is not None and not model.wave and not np.array_equal(offsets,self.metadata["offsets_hz"]):
            raise ValueError("Direct CSI heads require their checkpoint frequency grid")
        wave_start = perf_counter()
        basis = self.operators.bases(prepared,offsets)
        wave_seconds = perf_counter()-wave_start
        model_start = perf_counter()
        if model is None:
            links = basis.sum(axis=1)
        else:
            links = model.forward(pack([prepared],[basis]))[0][0]*model.scale
        H = prepared.assemble(links)
        los = np.zeros(prepared.shape,bool)
        los[prepared.users,prepared.receivers,prepared.transmitters] = prepared.los
        context_match = bool(model and self.metadata.get("compatibility")==compatibility(self.config)
                             and np.array_equal(offsets,self.metadata.get("offsets_hz")))
        return dict(H=H,rx_valid=prepared.mask(),geometric_LOS=los,frequency_offsets_hz=offsets,
                    physical_timestamp=physical["timestamp"],channel_gain=np.mean(abs(H)**2,axis=(-2,-1)),
                    calibration_scope="Pilot context; uncertainty uncalibrated" if context_match else "Unknown context",
                    uncertainty=None,model=kind,label_scope=self.metadata.get("label_scope"),
                    delay_s=prepared.lengths/299792458.,candidate_valid=abs(prepared.gains)>0,
                    timing_seconds=dict(geometry=prepared.geometry_seconds,wave_basis=wave_seconds,
                    model_and_aggregation=perf_counter()-model_start,total=perf_counter()-total))

    def evaluate_actions(self,state,candidate_actions,*,duration_s,frequency_grid=None,port_selection=None):
        """Independent legal branches. Optional observations expose only selected ports."""
        self._check_state(state)
        evaluations = []
        for action in candidate_actions:
            began = perf_counter()
            successor = self.step(state,action,duration_s=duration_s)
            mechanical_seconds = perf_counter()-began
            result = self.predict_channel(successor,frequency_grid)
            result["timing_seconds"]["mechanics"] = mechanical_seconds
            result["timing_seconds"]["including_mechanics"] = perf_counter()-began
            if port_selection is not None:
                reduced = np.asarray(result["H"][port_selection]).copy()
                result = dict(observed_H=reduced,physical_timestamp=result["physical_timestamp"],
                              timing_seconds=result["timing_seconds"],uncertainty=result["uncertainty"])
            evaluations.append((successor,result))
        return evaluations
