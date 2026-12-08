"""Finite offline static reflection sequence cache for the control experiment."""
from itertools import product
from pathlib import Path
import json
from time import perf_counter
import numpy as np

from wiwo_ma.neural_sim.geometry import image_path
from wiwo_ma.neural_sim.wave import field, propagation, reflect, rotations, unit
from wiwo_ma.platform.config import frequency_offsets


class CachedPlanes:
    def __init__(self,wave_field,training_states):
        if wave_field.geometry.surface_index is not None:
            raise ValueError("Plane-cache baseline currently supports finite controlled scenes")
        self.field = wave_field
        surfaces = wave_field.geometry.static
        paths = []
        for word in [*(tuple([s]) for s in surfaces),*product(surfaces,repeat=2)]:
            if len(word)==2 and word[0] is word[1]:
                continue
            for state in training_states:
                tx,rx = self.endpoints(state)
                chain,valid = image_path(tx,rx,word)
                if np.any(valid) and np.any(wave_field.geometry.visible(chain,np.empty((0,3,3)),valid)):
                    paths.append(word)
                    break
        self.paths = paths

    @staticmethod
    def endpoints(state):
        tx = np.asarray(state["tx_port_positions"],float)
        rx = np.asarray(state["rx_port_positions"],float)
        return np.tile(tx,(len(rx),1)),np.repeat(rx,len(tx),axis=0)

    def predict(self,state):
        started = perf_counter()
        p = self.field.prepare(state,legs=False)
        tx,rx = self.endpoints(state)
        cfg = self.field.config
        radio = cfg["radio"]
        offsets = frequency_offsets(cfg)
        out = p.direct.copy().reshape(len(tx),len(offsets))
        angles = {key:rotations(np.asarray(state[key+"_port_orientations_rad"])) for key in ("rx","tx")}
        slants = {key:np.asarray(state[key+"_port_map"])[:,-1] for key in ("rx","tx")}
        n_tx,n_rx = p.direct.shape[1],p.direct.shape[0]
        tx_rot = np.tile(angles["tx"],(n_rx,1,1))
        rx_rot = np.repeat(angles["rx"],n_tx,axis=0)
        tx_slant = np.tile(slants["tx"],n_rx)
        rx_slant = np.repeat(slants["rx"],n_tx)
        for path in self.paths:
            chain,valid = image_path(tx,rx,path)
            mask = dict(static_segments=0,dynamic_segments=0,reused_static_segments=0,
                        static_visibility_s=0.,dynamic_visibility_s=0.)
            for a,b in zip(chain,chain[1:]):
                ids = np.flatnonzero(valid)
                valid[ids] &= self.field.visibility.test(a[ids],b[ids],state["actors"],mask)
            rays = [b-a for a,b in zip(chain,chain[1:])]
            length = sum(np.linalg.norm(segment,axis=1) for segment in rays)
            rays = [unit(segment) for segment in rays]
            electric = field(radio["tx_pattern"],radio["tx_polarization"],tx_slant,tx_rot,rays[0])
            for i,surface in enumerate(path):
                electric = reflect(electric,rays[i],rays[i+1],surface.normal,surface.material,radio["carrier_hz"])
            receive = field(radio["rx_pattern"],radio["rx_polarization"],rx_slant,rx_rot,-rays[-1])
            coefficient = np.where(valid,np.sum(electric*receive,axis=-1),0.)
            out += coefficient[:,None]*propagation(length,radio["carrier_hz"],offsets)
        return out.reshape(p.direct.shape),perf_counter()-started

def evaluate_cache(dataset,output,allow_engineering=False):
    from .field import WaveField
    from .train import load_groups,percentiles,summary

    source,groups = load_groups(dataset,allow_engineering)
    field = WaveField(groups[0]["config"])
    train = [g for g in groups if g["split"]=="train"]
    test = [g for g in groups if g["split"].startswith("test_")]
    began = perf_counter()
    cache = CachedPlanes(field,[state for g in train for state in g["states"]])
    compile_s = perf_counter()-began
    rows = [[cache.predict(s) for s in g["states"]] for g in test]
    predicted = np.asarray([[x[0] for x in row] for row in rows])
    report = dict(label_source=source,n_cached_static_plane_chains=len(cache.paths),compile_s=compile_s,
                  query_s=percentiles([x[1] for row in rows for x in row]),metrics=summary(predicted,test))
    Path(output).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report
