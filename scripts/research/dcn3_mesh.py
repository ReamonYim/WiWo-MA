"""FP64 actor-local traversal, candidate-plane membership, and modal geometry."""

import argparse
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from dcn_field import compose


@triton.jit
def _interval(origin, direction, lo, hi):
    safe = tl.abs(direction) >= 1e-15
    v = (1. / tl.where(safe,direction,1.))
    a = (lo-origin)*v
    b = (hi-origin)*v
    hit = safe | ((origin>=lo)&(origin<=hi))
    return tl.where(safe,tl.minimum(a,b),-1e30),tl.where(safe,tl.maximum(a,b),1e30),hit


@triton.jit
def _traverse(A,B,Mask,Box,Nodes,Tri,Out,
              N:tl.constexpr,TOTAL:tl.constexpr,LEAF:tl.constexpr,R:tl.constexpr):
    ix=tl.program_id(0)*R+tl.arange(0,R)
    enabled=tl.load(Mask+ix,ix<N,0).to(tl.int1)
    x=tl.load(A+ix*3,ix<N,0)
    y=tl.load(A+ix*3+1,ix<N,0)
    z=tl.load(A+ix*3+2,ix<N,0)
    dx=tl.load(B+ix*3,ix<N,0)-x
    dy=tl.load(B+ix*3+1,ix<N,0)-y
    dz=tl.load(B+ix*3+2,ix<N,0)-z
    margin=(2e-5 / tl.maximum(tl.sqrt(dx*dx+dy*dy+dz*dz),2e-5))
    node=tl.where(enabled,0,TOTAL)
    hits=tl.full((R,),False,tl.int1)
    while tl.sum((node<TOTAL).to(tl.int32),0)>0:
        valid=node<TOTAL
        l0,l1,h0=_interval(x,dx,tl.load(Box+node*6,valid,0),tl.load(Box+node*6+3,valid,0))
        l2,l3,h1=_interval(y,dy,tl.load(Box+node*6+1,valid,0),tl.load(Box+node*6+4,valid,0))
        l4,l5,h2=_interval(z,dz,tl.load(Box+node*6+2,valid,0),tl.load(Box+node*6+5,valid,0))
        intersect=valid&h0&h1&h2&(tl.maximum(tl.maximum(tl.maximum(l0,l2),l4),0.)<=
                                tl.minimum(tl.minimum(tl.minimum(l1,l3),l5),1.))
        n=tl.load(Nodes+node*4+3,intersect,0)
        test=intersect&(n>0)
        if tl.sum(test.to(tl.int32),0)>0:
            first=tl.load(Nodes+node*4+2,test,0)
            j=tl.arange(0,LEAF)
            entry=(first[:,None]+j[None,:])*9
            mask=test[:,None]&(j[None,:]<n[:,None])
            ax=tl.load(Tri+entry,mask,0)
            ay=tl.load(Tri+entry+1,mask,0)
            az=tl.load(Tri+entry+2,mask,0)
            u0=tl.load(Tri+entry+3,mask,0)
            u1=tl.load(Tri+entry+4,mask,0)
            u2=tl.load(Tri+entry+5,mask,0)
            v0=tl.load(Tri+entry+6,mask,0)
            v1=tl.load(Tri+entry+7,mask,0)
            v2=tl.load(Tri+entry+8,mask,0)
            p0=dy[:,None]*v2-dz[:,None]*v1
            p1=dz[:,None]*v0-dx[:,None]*v2
            p2=dx[:,None]*v1-dy[:,None]*v0
            det=u0*p0+u1*p1+u2*p2
            nonzero=tl.abs(det)>1e-12
            inv=(1. / tl.where(nonzero,det,1.))
            w0=x[:,None]-ax
            w1=y[:,None]-ay
            w2=z[:,None]-az
            u=(w0*p0+w1*p1+w2*p2)*inv
            r0=w1*u2-w2*u1
            r1=w2*u0-w0*u2
            r2=w0*u1-w1*u0
            v=(dx[:,None]*r0+dy[:,None]*r1+dz[:,None]*r2)*inv
            t=(v0*r0+v1*r1+v2*r2)*inv
            found=mask&nonzero&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>margin[:,None])&(t<1-margin[:,None])
            hits |= tl.sum(found.to(tl.int32),1)>0
        escape=tl.load(Nodes+node*4+1,valid,TOTAL)
        node=tl.where(hits,TOTAL,tl.where(intersect&(n==0),node+1,escape))
    tl.store(Out+ix,hits,ix<N)


class Mesh:
    def __init__(self,path,device):
        with np.load(path) as f:
            self.box=torch.as_tensor(f["bounds"],device=device).contiguous()
            self.nodes=torch.as_tensor(f["node"],device=device).contiguous()
            self.edges=torch.as_tensor(f["edges"],device=device).contiguous()
            self.leaf=int(f["leaf"])

    def blocked(self,a,b,mask):
        a,b=torch.broadcast_tensors(a,b)
        mask=torch.broadcast_to(mask,a.shape[:-1]).contiguous()
        out=torch.empty_like(mask)
        _traverse[(triton.cdiv(mask.numel(),32),)](a.contiguous(),b.contiguous(),
              mask,self.box,self.nodes,self.edges,out,mask.numel(),len(self.nodes),self.leaf,32,num_warps=4,enable_fp_fusion=False)
        return out


def local_roots(atlas,state,coords):
    R=state["actor_r"][:,None,None,None]
    T=state["actor_c"][:,None,None,None]
    def local(p):
        return ((p-T)[...,None,:]@R)[...,0,:]
    return local(state["tx"][:,None,:,None]),local(state["rx"][:,:,None,None]),[
        torch.where(atlas.moving[...,j,None],coords[...,j,:],local(coords[...,j,:])) for j in range(3)]


def modal_mesh(atlas,state,packet,mesh):
    k,g,L,box,(coords,parameter,clearance),valid=packet
    start,end,points=local_roots(atlas,state,coords)
    pres=state["present"][:,None,None,None]
    occupied=atlas.occupied
    old=start
    obstructed=torch.zeros_like(L,dtype=torch.bool)
    membership=torch.ones_like(obstructed)
    for j,p in enumerate(points):
        a=atlas.active[...,j]
        obstructed |= mesh.blocked(old,p,pres&occupied&a)
        # A very short normal segment validates support on the same physical
        # plane neighborhood. Numerical edge cases remain uncertified offline.
        normal=atlas.normal[...,j,:]
        moving=atlas.moving[...,j]
        step=normal*.00012
        hit=mesh.blocked(p-step,p+step,pres&occupied&moving)
        membership &= ~moving|~pres|hit
        old=torch.where(a[...,None],p,old)
    obstructed |= mesh.blocked(old,end,pres&occupied)
    actor_valid=occupied & valid.bool() & membership & ~obstructed & (~atlas.moving.any(-1)|pres)
    return obstructed, actor_valid, membership


def compose_coeff(kernel,static,gate,actor):
    return compose(kernel,static*gate+actor),compose(kernel,actor),compose(kernel,static)


def verify_traversal(root):
    from wiwo_ma.neural_sim_v3.native import write_json

    device = torch.device("cuda:0")
    mesh = Mesh(root / "actor-bvh.npz", device)
    with np.load(root / "actor-ray-probes.npz", allow_pickle=False) as probes:
        a, b, mask = (torch.as_tensor(probes[k], device=device) for k in ("a", "b", "mask"))
        result = mesh.blocked(a, b, mask).cpu().numpy()
        known = probes["known"]
        mismatch = int(np.count_nonzero(result != known))
    write_json(root / "actor-ray-parity.json", dict(
        cases=len(known), mismatch=mismatch, device=torch.cuda.get_device_name(device)))
    if mismatch:
        raise RuntimeError(f"Actor GPU traversal disagreed with the CPU reference on {mismatch} segments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    verify_traversal(parser.parse_args().out)
