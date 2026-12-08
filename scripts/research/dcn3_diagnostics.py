"""Timed Actor geometry component and post-freeze unseen-region span bounds."""

import json
import argparse
from pathlib import Path
from time import perf_counter

import torch

from dcn2_fit import geometry,load_atlas
from dcn2_oracle import spectral_oracle
from dcn3_fit import OUT,group_data,read_checkpoint
from dcn3_mesh import Mesh,modal_mesh
from dcn_fit import dump,sha,summarize,take


def exact_timer(call, repeats):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    values=[]
    for _ in range(repeats):
        b=perf_counter()
        call()
        torch.cuda.synchronize()
        values.append(perf_counter()-b)
    return summarize(values)


@torch.inference_mode()
def run(out):
    dataset=out/"dataset"
    meta=json.loads((dataset/"manifest.json").read_text())
    dev=torch.device("cuda:0")
    p=out/"model-learn"
    m,ck=read_checkpoint(p,dataset,dev)
    mesh=Mesh(out/"actor-bvh.npz",dev)
    spans=[]
    profile={}
    for tag in ("cert-12","cert-14","cert-15"):
        row=next(x for x in meta["groups"] if x["group"]==tag)
        s,t,f=group_data(dataset,row,dev)
        site=row["site"]
        a=load_atlas(dataset,meta,site,22,f,dev)
        k=geometry(a,s)
        mask=modal_mesh(a,s,k,mesh)
        h=m(a,s,k,ck["calibration"][site],mask)[0][0]
        spec={}
        g,length,_=a.operands(s,interaction=False)
        for order in (1,3):
            valid=(a.kind==0)|((a.kind>0)&mask[1]&((a.kind==1)|(order==3)))
            ker=g[...,None]*a.phase(length)*valid[...,None]
            y=t["H"].to(torch.complex128)
            fit,_,_,_,_=spectral_oracle(ker,y,ck["calibration"][site]["center"].to(torch.complex128),1e-3)
            error=(fit-y).abs().square().sum((1,2,3))/y.abs().square().sum((1,2,3))
            spec[str(order)]=summarize(error[4:])
        zz=(h-t["H"]).abs().square().sum((1,2,3))/t["H"].abs().square().sum((1,2,3))
        spans.append(dict(group=tag,kind=row["fold"],current_on=summarize(zz[4:]),cutoff=1e-3,span=spec))
        if tag=="cert-14":
            for n in (1,8):
                query=take(s,slice(4,5)) if n==1 else s
                raw=geometry(a,query)
                cert=modal_mesh(a,query,raw,mesh)
                profile[str(n)]=dict(geometry_and_kernel=exact_timer(lambda:geometry(a,query),15),
                                     local_mesh_interaction=exact_timer(lambda:modal_mesh(a,query,raw,mesh),15),
                                     coeff_field_reduce=exact_timer(lambda:m(a,query,raw,ck["calibration"][site],cert),15))
    dump(out/"post-freeze-diagnostics.json",dict(
        source=sha(p/"frozen.pt"),frozen_spans=spans,phase_scope="Strict physical CFR projection using target CFR, not deployment.",
        synchronized_eager_gpu_stage_seconds=profile))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
