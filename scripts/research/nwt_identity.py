"""Native propagation identity and multiplicity sensitivity. Original rows are read only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.constants import c

from nwt_native_results import frame
from nwt_transport_study import reconstruct
from wiwo_ma.neural_sim.wave import unit
from wiwo_ma.neural_sim_v3.analysis import Ray, match_paths
from wiwo_ma.neural_sim_v3.native import nmse


def score_clusters(rays,tolerance):
    families=defaultdict(list)
    for ray in rays:
        families[(ray.word,ray.primitives)].append(ray)
    groups=[]
    for items in families.values():
        local=[]
        for ray in items:
            for group in local:
                # Complete-link constraint prevents chains of close duplicates
                # from swallowing geometrically distinct branches.
                def compatible(other):
                    vertex=np.linalg.norm(ray.points-other.points,axis=1).max()
                    out=unit(ray.points[1]-ray.points[0])
                    other_out=unit(other.points[1]-other.points[0])
                    incoming=unit(ray.points[-1]-ray.points[-2])
                    other_in=unit(other.points[-1]-other.points[-2])
                    angle=max(np.arccos(np.clip(out@other_out,-1,1)),
                              np.arccos(np.clip(incoming@other_in,-1,1)))
                    if ray.terms.keys()!=other.terms.keys():
                        return False
                    length=max(abs(ray.terms[p][1]-other.terms[p][1])*c for p in ray.terms)
                    return max(vertex,length)<=tolerance and angle<=.01
                if all(compatible(existing) for existing in group):
                    group.append(ray)
                    break
            else:
                local.append([ray])
        groups.extend(local)
    representatives=[]
    for group in groups:
        a=group[0]
        # The archived coefficient already includes the carrier, so adding
        # complex coefficients adds the factors without a second carrier phase.
        terms={p:(sum(r.terms[p][0] for r in group),delay) for p,(_,delay) in a.terms.items()}
        representatives.append(Ray(a.word,a.points,a.primitives,terms))
    return groups,representatives


def study(source):
    result={}
    data={}
    for prefix in ("nominal","no_actor","lower_loss","conductive_parts","archived_brick"):
        for t in range(3):
            tag=f"{prefix}_{t}"
            data[tag]=frame(source/tag)
    for tag,(_,_,h,f,rays,_) in data.items():
        assessments={}
        for threshold in (.001,.01,.10):
            g,rep=score_clusters(rays,threshold)
            combined=reconstruct(rep,h.shape,f)
            discard=reconstruct([x[0] for x in g],h.shape,f)
            assessments[str(threshold)]=dict(packet_count=len(g),raw_terms_retained_in_packets=len(rays),
                largest_raw_multiplicity=max(map(len,g),default=0),
                coherent_delay_compression_nmse=nmse(combined,h),discarding_duplicates_nmse=nmse(discard,h))
        result[tag]=dict(native_spatial_records=len(rays),separation=assessments)
    contrasts={}
    for t in range(3):
        ref=data[f"nominal_{t}"]
        for recipe in ("no_actor","lower_loss","conductive_parts","archived_brick"):
            other=data[f"{recipe}_{t}"]
            pairs,amb=match_paths(ref[4],other[4])
            contrasts[f"{recipe}_{t}"]=dict(matched=len(pairs),ambiguous=amb,
                 reference_rays=len(ref[4]),query_rays=len(other[4]),cfr_nmse=nmse(other[2],ref[2]))
    return dict(scope="Archived native rows with fixed mechanism and seed. Cluster tolerances are a sensitivity sweep.",
                records=result,comparisons=contrasts,
                limit="Town02 ray-budget and seed stability require actual new converged cost probe records.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    output=study(a.source)
    with a.out.open("x") as f:
        json.dump(output,f,indent=2,allow_nan=False)
        f.write("\n")
