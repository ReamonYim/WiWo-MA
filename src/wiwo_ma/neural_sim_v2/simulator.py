"""Counterfactual queries over fixed virtual scatterers and current actor geometry."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from wiwo_ma.neural_sim.simulator import NeuralSimulator, compatibility
from wiwo_ma.platform.config import validate, fingerprint, frequency_offsets
from wiwo_ma.platform.physics import PhysicalWorld
from .field import WaveField, pad_links
from .town import TownWorld, Vehicle, digest


def scene_identity(config):
    """Hash radio/model context and actual XML bytes before admitting weights."""
    from wiwo_ma.platform.scene_geometry import scene_xml
    return sha256((compatibility(config)+digest(scene_xml(config["scene"]))).encode()).hexdigest()


class NWaveSimulator(NeuralSimulator):
    def __init__(self,checkpoint=None,*,nodes=24,seed=117,vehicle_receipt=None):
        self.vehicle = Vehicle(vehicle_receipt) if vehicle_receipt else None
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.nodes,self.seed = nodes,seed

    def reset(self,configuration):
        config = validate(deepcopy(configuration))
        world = PhysicalWorld(config) if self.vehicle is None else TownWorld(config,self.vehicle)
        trained = metadata = None
        if self.checkpoint:
            with np.load(self.checkpoint,allow_pickle=False) as weights:
                metadata = json.loads(weights["metadata"].item())
                if metadata["schema"]!="wiwo-nwif-v2-a-slab" or metadata["scene"]!=scene_identity(config):
                    raise ValueError("Checkpoint does not match this scene and radio configuration")
                trained = np.asarray(weights["interaction"])
                nodes,seed = metadata["nodes"],metadata["seed"]
        else:
            nodes,seed = self.nodes,self.seed
        field = WaveField(config,nodes=nodes,seed=seed,vehicle=self.vehicle)
        fixed = field.cached_material_interaction()
        if metadata and (field.patches.identity!=metadata["patch_sha256"] or
                         trained.shape!=(3,len(field.patches.xyz),2,2) or
                         not np.isfinite(trained).all()):
            raise ValueError("Invalid or incompatible learned wave operator")
        self.config,self.world,self.field = config,world,field
        self.fixed,self.learned,self.metadata = fixed,trained,metadata
        self.identity = fingerprint(config)
        self._owner = object()
        return self._state()

    def predict_channel(self,state,frequency_grid=None,*,actor_update=None,
                        mode=None,rotation=True,dynamic=True,cache=True):
        self._check_state(state)
        t0 = perf_counter()
        state_ = self._observed_geometry(state.physical,actor_update)
        mode = mode or ("learned" if self.learned is not None else "cached_physical")
        if mode not in ("learned","cached_physical","los"):
            raise ValueError("Unknown wave mode")
        p = self.field.prepare(state_,frequency_grid,dynamic=dynamic,rotation=rotation,cache=cache,legs=mode!="los")
        interaction_start = perf_counter()
        if mode=="learned":
            if self.learned is None:
                raise ValueError("Learned mode requires a compatible checkpoint")
            # These direction-conditioned Jones coefficients were fitted
            # offline. Online work is bounded contractions, not path search.
            interaction = self.learned
        else:
            interaction = self.fixed
        interaction_s = perf_counter()-interaction_start
        start = perf_counter()
        links = p.direct if mode=="los" else p.synthesize(interaction)
        H, valid = pad_links(links,p.rx_map)
        los,_ = pad_links(p.los,p.rx_map)
        return dict(H=H,rx_valid=valid,geometric_LOS=los,uncertainty=None,mode=mode,
                    channel_gain=np.mean(abs(H)**2,axis=(-2,-1)),
                    physical_timestamp=state_["timestamp"],
                    label_scope=None if self.metadata is None else self.metadata["label_source"],
                    frequency_offsets_hz=frequency_offsets(self.config) if frequency_grid is None else frequency_grid,
                    timing_seconds=dict(p.profile,interaction_lookup_s=interaction_s,
                                        coherent_synthesis_s=perf_counter()-start,total=perf_counter()-t0))

    @staticmethod
    def partial_observation(result,selection):
        if selection is None:
            raise ValueError("Explicit port/frequency selection required")
        valid = np.broadcast_to(result["rx_valid"][...,None,None],result["H"].shape)
        return dict(observed_H=np.asarray(result["H"][selection]).copy(),
                    observed_valid=np.asarray(valid[selection]).copy(),
                    physical_timestamp=result["physical_timestamp"],
                    uncertainty=result["uncertainty"],timing_seconds=dict(result["timing_seconds"]))

    def batched_evaluate_actions(self,state,candidate_actions,*,duration_s,
                                 frequency_grid=None,port_selection=None,actor_update=None,**channel_kwargs):
        """Evaluate independent legal branches with exact cached factors.

        Branches share static scene and actor time. The mechanics engine still
        advances every branch and runs its original intermediate constraints.
        """
        self._check_state(state)
        result = []
        for action in candidate_actions:
            start = perf_counter()
            successor = self.step(state,action,duration_s=duration_s,actor_update=actor_update)
            mechanics_s = perf_counter()-start
            prediction = self.predict_channel(successor,frequency_grid,**channel_kwargs)
            prediction["timing_seconds"].update(mechanics_s=mechanics_s,including_mechanics=perf_counter()-start)
            if port_selection is not None:
                prediction = self.partial_observation(prediction,port_selection)
            result.append((successor,prediction))
        return result

    def evaluate_actions(self,state,candidate_actions,**kwargs):
        return self.batched_evaluate_actions(state,candidate_actions,**kwargs)
