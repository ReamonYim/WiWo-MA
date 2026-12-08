"""Read a bounded set of Actor/building chains with FP64 finite visibility."""

import numpy as np
import torch

from dcn4_actor import rigid
from dcn4_city import digest, read
from dcn_field import C, antenna, dot, reflect
from ssnaes_v2_numeric import dense


def normalized(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1.e-14)


def finite(point,triangle):
    a,b,c=triangle.unbind(-2)
    u,v,q=b-a,c-a,point-a
    uu,uv,vv=dot(u,u),dot(u,v),dot(v,v)
    uq,vq=dot(u,q),dot(v,q)
    den=uu*vv-uv.square()
    alpha=(vv*uq-uv*vq)/den.clamp_min(1.e-20)
    beta=(uu*vq-uv*uq)/den.clamp_min(1.e-20)
    return (den>1.e-20)&(alpha>=-1.e-7)&(beta>=-1.e-7)&(alpha+beta<=1.+1.e-7)


def trace(x,link,local,material,moving,r,order):
    t,u=link%64,link//64
    tx,rx=x["tx"][:,t],x["rx"][:,u]
    c,rot=x["actor_c"][:,None,None,None],x["actor_r"][:,None,None,None]
    triangle=torch.where(moving[...,None,None],rigid(local,c,rot,False),local)
    origin=triangle[...,0,:]
    normal=normalized(torch.linalg.cross(triangle[...,1,:]-origin,triangle[...,2,:]-origin))
    unfolded=[tx]
    for j in range(order):
        p=unfolded[-1]
        n=normal[...,j,:]
        q=origin[...,j,:]
        unfolded.append(p-2.*dot(p-q,n)[...,None]*n)
    reverse=[rx]
    valid=x["present"][:,None].expand_as(rx[...,0])
    for j in range(order-1,-1,-1):
        n,q=normal[...,j,:],origin[...,j,:]
        end=reverse[-1]
        direction=unfolded[j+1]-end
        denominator=dot(direction,n)
        f=dot(q-end,n)/torch.where(abs(denominator)>1.e-11,denominator,1.)
        p=end+f[...,None]*direction
        reverse.append(p)
        valid=valid&(f>1.e-9)&(f<1.-1.e-9)&finite(p,triangle[...,j,:,:])
    points=[tx,*reversed(reverse)]
    for j in range(order):
        n,q=normal[...,j,:],origin[...,j,:]
        valid=valid&(dot(points[j]-q,n)*dot(points[j+2]-q,n)>0)
    segments=[b-a for a,b in zip(points,points[1:])]
    orientation=[normalized(p) for p in segments]
    local_c,local_r=c[:,:,0,0],rot[:,:,0,0]
    for a,b in zip(points,points[1:]):
        bad=r.city.blocked(a,b,valid)
        bad=bad|r.self_mesh.blocked(rigid(a,local_c,local_r,True),rigid(b,local_c,local_r,True),valid&~bad)
        valid=valid&~bad
    electric=antenna(x["tx_r"][:,t],orientation[0],True)
    for j in range(order):
        electric=reflect(electric,orientation[j],orientation[j+1],normal[...,j,:],material[...,j,:],r.carrier)
    length=sum(p.norm(dim=-1) for p in segments)
    sensor=antenna(x["rx_r"][:,u],-orientation[-1],False)
    gain=dot(electric,sensor)*C/(4*np.pi*r.carrier*length.clamp_min(1.e-14))
    return gain*valid,length,valid


class Mixed:
    def __init__(self,out,device,reflector):
        self.r=reflector
        f=out/"mixed-bank.npz"
        assert digest(f)==read(f.with_suffix(".json"))["sha256"]
        self.rows={}
        with np.load(f,allow_pickle=False) as z:
            for k in (2,3):
                if f"{k}_link" in z.files:
                    self.rows[k]=tuple(torch.as_tensor(z[f"{k}_{name}"],device=device) for name in
                                       ("link","triangle","material","moving"))

    def readout(self,x):
        r=self.r
        b=len(x["tx"])
        deck=torch.zeros((b,40*64,len(r.offsets)),dtype=torch.complex128,device=r.offsets.device)
        for order,(link,*views) in self.rows.items():
            g,l,_=trace(x,link,*views,r,order)
            wave=dense(g,l,r.carrier,r.offsets)
            deck=deck.index_add(1,link,wave)
        return deck.reshape(b,40,64,-1).to(torch.complex64)
