"""Measure high-energy native Actor multiplicity and single-plane Jones readout."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dcn4_city import OUT, read, write_json
from dcn4_reference import GROUPS, original
from nwt_accel_physics import wave_cpu
from nwt_native_support import ACTOR_PREFIX, SpecularFaces
from pnwo_dynamic_corpus import ASSETS
from pnwo_v2_geometry import stationary
from wiwo_ma.neural_sim.wave import rotations, unit
from wiwo_ma.platform.config import frequency_offsets


def ordered_actor(root):
    result = defaultdict(list)
    for p in root.glob("paths-*.npz"):
        with np.load(p, allow_pickle=False) as d:
            names = json.loads(str(d["object_map_json"]))
            actor = [int(k) for k,v in names.items() if v.startswith(ACTOR_PREFIX)]
            rows = ((d["interaction_types"]>0).sum(1)==1)&np.isin(d["object_ids"][:,0],actor)
            for r in np.flatnonzero(rows):
                key = (int(d["user"][r]), int(d["tx_port"][r]), names[str(d["object_ids"][r,0])], int(d["primitive_ids"][r,0]))
                result[key].append((complex(d["coefficient"][r]), float(d["delay_s"][r]), d["vertices"][r,0]))
    return result


def summarize(rows):
    if not rows:
        return None
    coeff, delay, point = zip(*rows, strict=True)
    return dict(count=len(coeff), one_abs=abs(coeff[0]), coherent_abs=abs(sum(coeff)),
                coefficient_span=max(abs(x-coeff[0]) for x in coeff),
                distance_span_m=(max(delay)-min(delay))*299792458.,
                vertex_span_m=max(np.linalg.norm(x-point[0]) for x in point))


def diagnose(out):
    report = {}
    for group in GROUPS:
        _, dirs = original(out, group)
        path = dirs["control"]
        cfg = read(path/"native-config.json")
        state = read(path/"physical-state.json")
        offsets = frequency_offsets(cfg)
        catalog = SpecularFaces(cfg, ASSETS)
        posed = catalog.pose(state)
        fp = ordered_actor(path)
        large = ordered_actor(out/"probe-200k"/group/"control")
        order = sorted(fp, key=lambda k:-abs(sum(x[0] for x in fp[k])))[:12]
        tmp = []
        for key in order:
            ue,tx,tag,id = key
            start, end = (np.asarray(state[k])[i:i+1] for k,i in (("tx_port_positions",tx),("rx_port_positions",ue)))
            ar, br = (rotations(np.asarray(state[k])[i:i+1])
                      for k,i in (("tx_port_orientations_rad",tx),("rx_port_orientations_rad",ue)))
            face,laws = catalog.triangles(tag,np.array([id]),posed)
            n = unit(np.cross(face[:,1]-face[:,0],face[:,2]-face[:,0]))
            p, okay = stationary(start,end,face[:,None],n[:,None])
            radio = cfg["radio"]
            wave = wave_cpu(radio,dict(legs=np.diff(p,axis=1),normals=n[:,None],materials=laws[0][None,None],
                                      tx=ar,rx=br,carrier=radio["carrier_hz"],offsets=offsets))[0]
            tmp.append(dict(link=[ue,tx], object=tag, primitive=id, finite=bool(okay[0]),
                            plane_coefficient_abs=float(abs(wave[0])),
                            specular_point=p[0,1], raw100=summarize(fp[key]), raw200=summarize(large.get(key))))
        report[group] = dict(groups=tmp, raw_keys_100k=len(fp), raw_keys_200k=len(large))
    write_json(out/"multiplicity-audit.json", dict(groups=report, scope="First 12 coherent one-primitive groups. Single-plane coefficient excludes visibility, which is audited independently."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    diagnose(parser.parse_args().out)
