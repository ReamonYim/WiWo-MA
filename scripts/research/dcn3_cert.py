"""Offline local certificates independent of the CUDA traversal implementation."""

import argparse
from pathlib import Path

import numpy as np

from dcn3_capture import OUT
from pnwo_dynamic_corpus import ASSETS
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v2.visibility import CompiledVisibility
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import ROOT


class Certifier:
    def __init__(self):
        self.vehicle=Vehicle(ASSETS/"vehicle-receipt.json")
        self.mesh=CompiledVisibility(self.vehicle.local_bvh,ROOT/"artifacts/neural_sim_v2/libvisibility.so")

    def hits(self,a,b,mask):
        a,b=np.broadcast_arrays(a,b)
        mask=np.broadcast_to(mask,a.shape[:-1])
        z=np.zeros(mask.shape,bool)
        if mask.any():
            z[mask]=self.mesh.blocked(a[mask],b[mask])
        return z

    def packet(self,pose,tables):
        """Check Actor intersections at fixed geometric image paths in every frame."""
        n,d,moving,active,occ=(np.repeat(tables[x],4,axis=1) for x in
                               ("normal","offset","moving","active","occupied"))
        results=[]
        for i,tx in enumerate(pose["tx"]):
            if not pose["present"][i]:
                results.append(dict(blocked=np.zeros(occ.shape,bool),
                                    valid=occ&~moving.any(-1),surface=np.ones(occ.shape,bool)))
                continue
            rx=pose["rx"][i][:,None,None,:]
            tx=tx[None,:,None,:]
            r,t=pose["actor_r"][i],pose["actor_c"][i]
            world=np.where(moving[...,None],n@r.T,n)
            shift=d+np.where(moving,(world*t).sum(-1),0.)
            images=[tx]
            for j in range(3):
                v=world[...,j,:]
                p=images[-1]-2*((v*images[-1]).sum(-1)-shift[...,j])[...,None]*v
                images.append(np.where(active[...,j,None],p,images[-1]))
            end=rx
            points=[]
            on_ray=np.ones(occ.shape,bool)
            for j in reversed(range(3)):
                line=images[j+1]-end
                v=world[...,j,:]
                align=(v*line).sum(-1)
                l=(shift[...,j]-(end*v).sum(-1))/np.where(abs(align)<1e-10,1.,align)
                x=end+line*l[...,None]
                end=np.where(active[...,j,None],x,end)
                points.append((end-t)@r)
                on_ray &= ~active[...,j] | ((l>=-.001)&(l<=1.001))
            blocked=np.zeros(occ.shape,bool)
            surface=np.ones(occ.shape,bool)
            start=(tx-t)@r
            for j,x in enumerate(reversed(points)):
                is_active=active[...,j]
                blocked |= self.hits(start,x,occ&is_active)
                step=n[...,j,:]*.00012
                present=self.hits(x-step,x+step,moving[...,j]&occ)
                surface &= ~moving[...,j] | present
                start=np.where(is_active[...,None],x,start)
            blocked |= self.hits(start,(rx-t)@r,occ)
            results.append(dict(blocked=blocked,valid=occ&on_ray&surface&~blocked,surface=surface))
        return {x:np.stack([line[x] for line in results]) for x in results[0]}


def probe(out):
    c=Certifier()
    rng=np.random.default_rng(34402)
    # Cover exterior, inside, grazing mesh and active masks deterministically.
    a=np.concatenate((rng.uniform(-6.,6.,(4096,3)),rng.uniform(-1.9,1.9,(2048,3))))
    b=np.concatenate((rng.uniform(-6.,6.,(4096,3)),rng.uniform(-1.9,1.9,(2048,3))))
    mask=rng.random(len(a))>.10
    c0=c.hits(a,b,mask)
    np.savez(out/"actor-ray-probes.npz",a=a,b=b,mask=mask,known=c0)
    write_json(out/"actor-ray-probes.json",dict(cases=len(a),hits=int(c0.sum()),
               scope="Independent exact actor-local mesh segment predicates, FP64."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    probe(p.parse_args().out)
