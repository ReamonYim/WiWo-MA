"""Full64 scene-local interpolation and low-rank residual controls."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from dcn3_runtime import field_backend
from dcn4_city import V3, read, write_json
from ssnaes_evaluate import score
from ssnaes_model import delta_scale, sq
from ssnaes_physics import OUT
from ssnaes_train import episode


def geometry_key(x):
    tx=x[:,:192].reshape(-1,16,4,3).mean(2).flatten(1)
    angle=x[:,192:384].reshape(-1,16,4,3)[:,:,0].flatten(1)
    return torch.cat((tx*4,angle*6,x[:,384:504]*5,x[:,624:627]*.3,x[:,627:639]*.7),-1).float()


def interpolate(x, p, length, freq, anchors, residual):
    distances=torch.cdist(geometry_key(x),anchors,compute_mode="donot_use_mm_for_euclid_dist")
    minimum,index=distances.topk(4,largest=False)
    weight=1./(.015**2+minimum.square())
    weight=weight/weight.sum(-1,keepdim=True)
    ret=[]
    for state,base,L,idx,r in zip(x,p,length,index,weight,strict=True):
        correction=(residual[idx]*r[:,None,None,None]).sum(0)
        limit=.6*sq(base).mean(-1).sqrt()
        correction=correction*torch.minimum(torch.ones_like(limit),limit/sq(correction).mean(-1).sqrt().clamp_min(1e-12))[...,None]
        ret.append(base+correction*delta_scale(L,freq))
    return torch.stack(ret)


@torch.inference_mode()
def use(out):
    t=perf_counter()
    destination=out/"evaluation/baselines.json"
    if destination.exists():
        raise FileExistsError(destination)
    d=torch.device("cuda:0")
    summary=read(out/"dataset/manifest.json")["episodes"]
    anchors,residuals=[],[]
    for r in summary:
        if r["split"]!="train":
            continue
        (pack,p,_,_,length,f),y=episode(out,r,d)
        anchor=slice(0,r["steps"],4)
        anchors.append(geometry_key(pack[anchor]))
        residuals.append((y[anchor]-p[anchor])*delta_scale(length[anchor],f).conj())
    xyz=torch.cat(anchors)
    h=torch.cat(residuals)
    r=h.flatten(1)
    eig,vec=torch.linalg.eigh(r@r.adjoint())
    mode=vec[:,-8:]
    rank_h=((mode@mode.adjoint())@r).reshape_as(h)
    legacy=field_backend(V3/"dataset",V3/"model-mesh/frozen.pt","v3-00","v3",V3/"actor-bvh.npz",d)[0]
    traces={}
    for q in summary:
        if q["split"]=="train":
            continue
        (pack,p,_,_,length,f),y=episode(out,q,d)
        n=q["steps"]
        others=dict(v3=torch.cat([legacy(z) for z in pack[:n].split(4)]),
                    spatial_lookup=interpolate(pack[:n],p[:n],length[:n],f,xyz,h),
                    rank8=interpolate(pack[:n],p[:n],length[:n],f,xyz,rank_h))
        traces[q["id"]]={k:score(x,y[:n]) for k,x in others.items()}
    write_json(destination,dict(rows=traces,offline_correction_anchors=len(xyz),
        latent_rank=8,latent_energy_fraction=float(eig[-8:].sum()/eig.sum()),
        scopes="Train-only poses and direct-range demodulated full-frequency residual. Search in physical coordinates.",
        total_wall_s=perf_counter()-t))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    use(p.parse_args().out)
