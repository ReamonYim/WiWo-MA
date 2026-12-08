"""Independently enumerate held-out Actor faces after the model is frozen."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn2_device import pose
from dcn4_city import digest, read, write_json
from ssnaes_model import sq
from ssnaes_v2_common import OUT
from ssnaes_v2_field import SceneField, actor_metrics, geometry_packets, load_choice, load_definition, physics


@torch.inference_mode()
def audit(out):
    target=out/"actor-independent.json"
    if target.exists():
        return
    frozen=out/"fit/frozen.json"
    fitted=read(frozen)
    d=torch.device("cuda:0")
    best=load_choice(out,d)
    records={}
    start=perf_counter()
    for row in read(out/"plan.json")["trajectories"]:
        if row["split"]!="test":
            continue
        ident=row["id"]
        samples=(0,5,8,13)
        label=geometry_packets(out,row)
        old=SceneField(row["site"],d)
        new=load_definition(out,row["site"],d)
        scenes=[]
        output={k:[] for k in ("V4","V2_physics","frozen")}
        with np.load(out/"certified"/f"{ident}.npz",allow_pickle=False) as a:
            native=torch.as_tensor(a["raw_components"][list(samples),3],device=d)
        records[ident]=results={}
        witnesses=[]
        for i in samples:
            p=torch.as_tensor(label[i:i+1],device=d)
            source=pose(p)
            geometry=new.field.reflector
            hits,detail=geometry.exhaustive(source)
            truth=np.zeros((40,64,64),np.complex128)
            for (u,tx,_), (_,_,_,wave,_) in hits.items():
                truth[u,tx]+=wave
            uncovered={}
            for variant,field in (("V4",old),("V2_physics",new)):
                data=field.geometry(p)
                _,af=physics(data,*field.radio,fast=True)
                output[variant].append(af[0])
                _,_,m,_,_,admitted,_=data
                candidates=admitted[0].nonzero()
                keys=field.field.variants[0]
                accepted=torch.stack((candidates[:,0],candidates[:,1],
                    geometry.plane[keys[candidates[:,2]]]),-1).cpu().tolist()
                selected={tuple(z) for z in accepted}
                omitted=set(hits)-selected
                added=selected-set(hits)
                denom=sum(float(np.sum(abs(v[3])**2)) for v in hits.values())
                excluded=sum(float(np.sum(abs(hits[k][3])**2)) for k in omitted)
                uncovered[variant]=dict(valid_support=len(selected),ground_truth_support=len(hits),
                    unrepresented=len(omitted),outside_exhaustive_set=len(added),
                    physical_mode_energy_recall=1.-excluded/max(denom,1e-30) if hits else None)
                if variant=="V2_physics":
                    output["frozen"].append(af[0] if best is None else best(data,*field.radio,fast=True)[1][0])
                assert m.shape[-1]==len(keys)
            witnesses.append(dict(frame=i,diagnostics=detail,representation=uncovered))
            scenes.append(torch.as_tensor(truth.astype(np.complex64),device=d))
        ref=torch.stack(scenes)
        coverage=torch.ones_like(ref[...,0],dtype=torch.bool)
        for name,h in output.items():
            data=torch.stack(h)
            results[name]=dict(coherent_NMSE=float(sq(data-ref).sum()/sq(ref).sum().clamp_min(1e-30)),
                event=actor_metrics(data,ref,coverage),
                raw_actor_NMSE=float(sq(data-native).sum()/sq(native).sum().clamp_min(1e-30)))
        results["witnesses"]=witnesses
        print(ident,len(witnesses),flush=True)
    write_json(target,dict(selected=fitted["selected"],frozen_sha256=digest(frozen),events=records,
        seconds=perf_counter()-start,scope="Full-mesh finite first-order Actor search on frozen held-out geometry, offline only. Native record labels scored separately."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    audit(p.parse_args().out)
