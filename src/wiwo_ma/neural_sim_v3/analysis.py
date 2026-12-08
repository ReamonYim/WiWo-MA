"""Paired native propagation diagnostics. Current paths are used only offline."""
from dataclasses import dataclass, field
import json
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from wiwo_ma.neural_sim.wave import unit
from wiwo_ma.neural_sim_v2.train import percentiles
from .native import LABEL_SOURCE, SCHEMA, digest, nmse
from .protocol import ma_actions


@dataclass
class Ray:
    # Physical endpoints and ordered object/type word, independent of SDK slot.
    word: tuple
    points: np.ndarray
    primitives: tuple
    terms: dict = field(default_factory=dict)

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.points,axis=0),axis=1).sum())


def read_frame(directory):
    receipt = json.loads((directory/"receipt.json").read_text())
    if receipt.get("label_source")!=LABEL_SOURCE:
        raise ValueError("Native original SDK path exports are required")
    for name,file_hash in receipt["file_hashes"].items():
        if digest(directory/name)!=file_hash:
            raise ValueError(f"Changed native frame file {name}")
    state = json.loads((directory/"physical-state.json").read_text())
    cfg = json.loads((directory/"config.json").read_text())
    rays = []
    for path in sorted(directory.glob("paths-*.npz")):
        raw = np.load(path,allow_pickle=False)
        objects = json.loads(str(raw["object_map_json"]))
        slots = {}
        for i,sdk_idx in enumerate(raw["sdk_indices"]):
            ue,rx_el,tx_spatial = (int(raw[k][i]) for k in ("user","rx_element","tx_spatial_source"))
            link = (ue,rx_el,tx_spatial)
            slot = (*link,int(sdk_idx[-1]))
            kinds = raw["interaction_types"][i]
            ok = kinds!=0
            word = (link,tuple((int(k),objects[str(int(o))])
                               for k,o in zip(kinds[ok],raw["object_ids"][i][ok])))
            vertices = np.vstack((raw["source_positions"][i],raw["vertices"][i][ok],raw["target_positions"][i]))
            primitives = tuple(map(int,raw["primitive_ids"][i][ok]))
            if slot not in slots:
                slots[slot] = Ray(word,vertices.astype(np.float64),primitives)
            ray = slots[slot]
            if ray.word!=word or not np.array_equal(ray.points,vertices) or ray.primitives!=primitives:
                raise ValueError("SDK polarization copies disagree on geometric ray")
            port = (ue,int(raw["rx_port"][i]),int(raw["tx_port"][i]))
            if port in ray.terms:
                raise ValueError("Duplicate SDK polarization term")
            ray.terms[port] = complex(raw["coefficient"][i]),float(raw["delay_s"][i])
        rays.extend(slots.values())
        raw.close()
    with np.load(directory/"channel.npz",allow_pickle=False) as content:
        h = content["H"]
        f = content["frequency_offsets_hz"].astype(np.float64)
    return cfg,state,h,f,rays


def match_paths(anchor,query,maximum_motion_m=.20):
    """One-to-one within object words, with unmatched rays and near ties."""
    left,right = {},{}
    for i,ray in enumerate(anchor):
        left.setdefault(ray.word,[]).append(i)
    for i,ray in enumerate(query):
        right.setdefault(ray.word,[]).append(i)
    matches,ambiguous = [],0
    for word,ix in left.items():
        jx = right.get(word,[])
        if not jx:
            continue
        cost = np.full((len(ix),len(jx)),1e9)
        for i,a in enumerate(ix):
            for j,b in enumerate(jx):
                delta = np.linalg.norm(anchor[a].points[1:-1]-query[b].points[1:-1],axis=1)
                length_delta = abs(anchor[a].length-query[b].length)
                if delta.max(initial=0.)<=maximum_motion_m and length_delta<=2*maximum_motion_m:
                    cost[i,j] = delta.mean() if len(delta) else length_delta
                    cost[i,j] += .05*length_delta
        for i,j in zip(*linear_sum_assignment(cost)):
            if cost[i,j]>=1e9:
                continue
            near = np.count_nonzero(abs(cost[i]-cost[i,j])<1e-4)>1
            near |= np.count_nonzero(abs(cost[:,j]-cost[i,j])<1e-4)>1
            # Remove ambiguous assignments from the persistent-only diagnostics.
            if near:
                ambiguous += 1
            else:
                matches.append((ix[i],jx[j]))
    return matches,ambiguous


def ray_energy(rays):
    return sum(abs(coefficient)**2 for ray in rays for coefficient,_ in ray.terms.values())


def diagnostic(anchor,query,base,actual,offsets,carrier):
    start = perf_counter()
    matches,ambiguous = match_paths(anchor,query)
    field = np.zeros(actual.shape,np.complex128)
    spread = np.zeros_like(field)
    ideal_matched = np.zeros_like(field)
    phase, motion, length, aoa, aod, gain_error = [],[],[],[],[],[]
    matched_reference = []
    switched_primitive = 0
    for i,j in matches:
        a,b = anchor[i],query[j]
        matched_reference.append(b)
        motion.extend(np.linalg.norm(a.points[1:-1]-b.points[1:-1],axis=1))
        length.append(b.length-a.length)
        switched_primitive += a.primitives!=b.primitives
        for points, angles in ((slice(0,2),aod),(slice(-2,None),aoa)):
            u = unit(np.diff(a.points[points],axis=0))[0]
            v = unit(np.diff(b.points[points],axis=0))[0]
            angles.append(float(np.arccos(np.clip(u@v,-1.,1.))))
        for port,(coefficient,delay) in b.terms.items():
            ideal_matched[port] += coefficient*np.exp(-2j*np.pi*delay*offsets)
            if port not in a.terms:
                continue
            original,delay_a = a.terms[port]
            shift = (b.length-a.length)/299792458.
            rotated = original*np.exp(-2j*np.pi*carrier*shift)
            transported = rotated*np.exp(-2j*np.pi*(delay_a+shift)*offsets)
            field[port] += transported
            spread[port] += transported*a.length/max(b.length,1e-12)
            if abs(original)>1e-18 and abs(coefficient)>1e-18:
                phase.append(float(np.abs(np.angle(rotated*coefficient.conjugate()))))
                gain_error.append(float(abs(20*np.log10(abs(coefficient)/abs(original)))))
    # Coherent actual power divided by pre-sum per-mode power. A low value can
    # reveal cancellation even when the missing rays carry little total energy.
    energy = ray_energy(query)
    total_energy = float(np.sum(abs(actual)**2))
    return dict(matched_spatial_rays=len(matches), ambiguous_assignments=ambiguous,
                lost_or_unresolved=len(anchor)-len(matches), born_or_unresolved=len(query)-len(matches),
                primitive_switches=switched_primitive, path_length_change_m=percentiles(length),
                reflector_motion_m=percentiles(motion), AoA_change_rad=percentiles(aoa),
                AoD_change_rad=percentiles(aod), per_polarization_phase_residual_rad=percentiles(phase),
                per_polarization_amplitude_change_db=percentiles(gain_error),
                physical_delta_nmse=nmse(field-base,actual-base),
                phase_and_spreading_delta_nmse=nmse(spread-base,actual-base),
                query_coefficient_matched_only_delta_nmse=nmse(ideal_matched-base,actual-base),
                matched_incoherent_energy_fraction=(ray_energy(matched_reference)/energy if energy else None),
                coherent_over_incoherent_energy=(total_energy/(len(offsets)*energy) if energy else None),
                offline_matching_wall_s=perf_counter()-start,
                scope="Retrospective, uses current native paths. Not an online proxy metric.")


def analyze_folder(folder):
    receipt = json.loads((folder/"run.json").read_text())
    if receipt.get("schema")!=SCHEMA or receipt.get("stage")!="ma":
        raise ValueError("A V3 native MA export is required")
    config,control,base,offsets,anchor = read_frame(folder/"control")
    carrier = config["radio"]["carrier_hz"]
    repeats = ("repeat","other_seed","higher_budget")
    noise = {}
    perturbations = {}
    for name in repeats:
        _,_,h,_,rays = read_frame(folder/f"{name}__control")
        matches,ambiguous = match_paths(anchor,rays)
        noise[name] = dict(CSI_nmse=nmse(h,base),matches=len(matches),ambiguous=ambiguous,
                           control_rays=len(anchor),variant_rays=len(rays))
        for move in ("x_plus_0.5mm","yaw_plus_0.05deg"):
            _,_,original,_,_ = read_frame(folder/move)
            _,_,variant,_,_ = read_frame(folder/f"{name}__{move}")
            perturbations.setdefault(move,{})[name] = dict(
                delta_disagreement_over_control_energy=nmse((variant-h)-(original-base)+base,base))
    floor = max((x["CSI_nmse"] for x in noise.values()),default=0.)
    actions = {}
    for name in ma_actions(config):
        if name=="control":
            continue
        cfg,state,h,f,rays = read_frame(folder/name)
        for key in ("timestamp","rx_port_positions","actors"):
            if control[key]!=state[key]:
                raise ValueError(f"Paired state changed {key}")
        if not np.array_equal(f,offsets) or cfg!=config:
            raise ValueError("Paired state changed propagation settings")
        effect = nmse(h,base)
        stability = perturbations.get(name,{})
        delta_floor = max((x["delta_disagreement_over_control_energy"] for x in stability.values()),default=0.)
        actions[name] = dict(relative_action_effect=effect, index_pairing_used=False, sensitivity=stability,
                             above_control_floor=effect>10*max(floor,1e-30),
                             resolved_under_budget_and_seed_probe=(effect>10*max(floor,delta_floor,1e-30)
                                                                   if stability else None),
                             **diagnostic(anchor,rays,base,h,offsets,carrier))
    return dict(label_source=LABEL_SOURCE,status="Offline_native_diagnostics",controls=noise,
                paired_actions=actions,source_run=str(folder),
                claim_limit="Current-state native ray geometry is diagnostic only. No online prediction tested.")
