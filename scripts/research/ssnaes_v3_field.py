"""Coherent field with exact endpoint reuse and geometry-validated Actor faces."""

from collections import Counter

import numpy as np
import torch
from torch import nn

from dcn2_device import pose
from dcn4_actor import rigid, spectrum
from dcn4_city import digest, read, write_json
from dcn4_dictionary import subset
from dcn4_field import coordinate_binding, interpolate
from dcn_field import C, antenna, dot, reflect
from ssnaes_v2_field import SceneField, synthesize
from ssnaes_v2_numeric import precise_spectrum
from ssnaes_v3_common import V2


def bank(out):
    target=out/"face-bank.json"
    if target.exists():
        return read(target)
    old=read(V2/"face-bank.json")["faces"]
    seen=[]
    energy=Counter()
    precedence=Counter()
    for row in read(out/"plan.json")["trajectories"]:
        if row["split"]!="train":
            continue
        for p in sorted((out/"all-actor"/row["id"]).glob("*.json")):
            archive=p.with_suffix(".npz")
            assert digest(archive)==read(p)["sha256"]
            seen.append(str(archive.relative_to(out)))
            with np.load(archive,allow_pickle=False) as rays:
                for face,value in zip(rays["identity"][:,2],abs(rays["gain"])**2,strict=True):
                    energy[int(face)]+=float(value)
    assert len(seen)==20
    for faces in old.values():
        for i,k in enumerate(faces):
            precedence[int(k)]+=1/(i+1)
    new=sorted(energy,key=lambda k:-energy[k])
    prior=sorted(precedence,key=lambda k:-precedence[k])
    faces={site:list(dict.fromkeys([*new[:24],*old[:12],*new[24:],*old[12:],*prior]))[:64]
           for site,old in old.items()}
    write_json(target,dict(faces=faces,training_frames=seen,candidate_budget=64,
        protocol="Train-only full-mesh finite geometry ranked by summed physical mode energy, plus frozen V2 prior."))
    return read(target)


def prepare(s,state,*,cache_wave=False):
    idx=coordinate_binding(state["rx"],s.anchor)
    n,d,laws,active,c,support=[x[idx] for x in (s.normal,s.offset,s.law,s.active,s.base,s.support)]
    images=[state["tx"][:,None,:,None,:]]
    rx=state["rx"][:,:,None,None,:]
    for j in range(3):
        normal=n[...,j,:]
        image=images[-1]-2.*(dot(images[-1],normal)-d[...,j])[...,None]*normal
        images.append(torch.where(active[...,j,None],image,images[-1]))
    ray=rx-images[-1]
    total=ray.norm(dim=-1).clamp_min(1e-14)
    last=ray/total[...,None]
    directions=[last]
    for j in range(2,-1,-1):
        normal,out=n[...,j,:],directions[-1]
        incoming=out-2.*dot(out,normal)[...,None]*normal
        directions.append(torch.where(active[...,j,None],incoming,out))
    directions.reverse()
    electric=antenna(state["tx_r"][:,None,:,None],directions[0],True)
    for j in range(3):
        field=reflect(electric,directions[j],directions[j+1],n[...,j,:],laws[...,j,:],s.fc)
        electric=torch.where(active[...,j,None],field,electric)
    signal=dot(electric,antenna(state["rx_r"][:,:,None,None],-last,False))*C/(4.*np.pi*s.fc*total)
    legs=[]
    end=rx
    for j in range(2,-1,-1):
        normal=n[...,j,:]
        to_image=images[j+1]-end
        denom=dot(to_image,normal)
        t=(d[...,j]-dot(end,normal))/torch.where(abs(denom)>1e-10,denom,1.)
        point=end+t[...,None]*to_image
        legs.append((end,point,active[...,j]))
        end=torch.where(active[...,j,None],point,end)
    unblocked=spectrum(signal*c,total,s.fc,s.freq) if cache_wave else None
    return signal,total,c,support,legs,(images[0],end),unblocked


def update(s,state,cache,*,fused=False):
    signal,total,c,support,legs,last,unblocked=cache
    visible=support & (abs(c)>0)
    present=state["present"][:,None,None,None]
    center=state["actor_c"][:,None,None,None]
    matrix=state["actor_r"][:,None,None,None]
    for a,b,active in legs:
        blocked=s.vehicle.blocked(rigid(a,center,matrix,True),rigid(b,center,matrix,True),active&visible&present)
        visible=visible&(~active|~blocked)
    a,b=last
    visible=visible&~s.vehicle.blocked(rigid(a,center,matrix,True),rigid(b,center,matrix,True),visible&present)
    if fused:
        amplitude=signal*visible*c
        direct=spectrum(amplitude[...,0],total[...,0],s.fc,s.freq)
        reflected=precise_spectrum(amplitude[...,1:],total[...,1:],s.fc,s.freq)
        return direct,reflected
    wave=spectrum(signal*visible*c,total,s.fc,s.freq) if unblocked is None else unblocked*visible[...,None]
    return wave[...,0,:],wave[...,1:,:].sum(-2)


def prepare_los(s,x):
    tx,rx=x["tx"][:,None],x["rx"][:,:,None]
    delta=rx-tx
    length=delta.norm(dim=-1)
    ray=delta/length.clamp_min(1e-14)[...,None]
    static=~s.city.blocked(tx,rx,torch.ones_like(length,dtype=torch.bool))
    g=dot(antenna(x["tx_r"][:,None],ray,True),antenna(x["rx_r"][:,:,None],-ray,False))*C/(4.*np.pi*s.fc*length)
    return tx,rx,g,length,static


def update_los(s,x,initial):
    a,b,g,length,static=initial
    c=x["actor_c"][:,None,None]
    r=x["actor_r"][:,None,None]
    actor=s.vehicle.blocked(rigid(a,c,r,True),rigid(b,c,r,True),static&x["present"][:,None,None])
    return spectrum(g*(static&~actor),length,s.fc,s.freq)


def features(x,g,l,angle,laws):
    tx=((x["tx"]-x["actor_c"][:,None])@x["actor_r"])[:,None,:,None,:]/100.
    rx=((x["rx"]-x["actor_c"][:,None])@x["actor_r"])[:,:,None,None,:]/100.
    axes=(*g.shape,3)
    one=torch.stack((angle,l.clamp_max(300.)/300.,g.abs().mul(8.e3).clamp_max(4.),
            laws[...,0].clamp_min(1.).log().expand(g.shape)/10.,
            laws[...,1].clamp_min(0.).log1p().expand(g.shape)/10.),-1)
    return torch.cat((one,tx.expand(axes),rx.expand(axes)),dim=-1).float()


class Evolution:
    def __init__(self,out,site,device,budget=64,physical_los=True,static_fused=False):
        self.scene=SceneField(site,device)
        self.reflector=self.scene.field.reflector
        self.static=self.scene.field.static
        b=bank(out)
        self.table=subset({"faces":{"expanded":b["faces"]}},"expanded",site,budget,self.reflector,device)
        self.physical_los=physical_los
        self.static_fused=static_fused
        self.key=None
        self.cache=None
        self.hits=0
        self.misses=0

    @property
    def radio(self):
        return self.scene.radio

    def prepare(self,x,*,cache_wave=False):
        return prepare(self.static,x,cache_wave=cache_wave and not self.static_fused),prepare_los(self.static,x) if self.physical_los else None

    def base(self,x,geometry):
        s=self.static
        pending,los=geometry
        a,b=update(s,x,pending,fused=self.static_fused)
        if los is not None:
            a=update_los(s,x,los)
        if self.scene.field.scales is not None:
            rx,scale=self.scene.field.scales
            b=b*interpolate(x["rx"],rx,scale)[...,None]
        return a,b

    def operands(self,packet,key=None,*,extract_features=True):
        x=pose(packet)
        if key is not None and key==self.key:
            self.hits+=1
            geometry=self.cache
        else:
            geometry=self.prepare(x,cache_wave=key is not None)
            if key is not None:
                self.misses+=1
                self.key,self.cache=key,geometry
        los,refl=self.base(x,geometry)
        ids,plane,n=self.table
        gain,length,angle,visible=self.reflector.dense(x,ids,plane,n)
        v=features(x,gain,length,angle,self.reflector.laws[ids]) if extract_features else None
        return los,refl,gain,length,v,visible

    def __call__(self,packet,model=None,*,fast=True,key=None):
        a=self.operands(packet,key,extract_features=model is not None)
        return physical(a,*self.radio,fast=fast) if model is None else model(a,*self.radio,fast=fast)


def physical(data,carrier,f,*,fast=False):
    los,refl,g,l,_,visible=data
    a=synthesize(g,l,carrier,f,visible,fast)
    return los+refl+a,a,los,refl


class CoherentCoefficient(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(11,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,data,carrier,f,*,fast=False):
        los,refl,g,l,v,visible=data
        z=torch.view_as_complex(self.net(v).tanh().contiguous())
        a=synthesize(g*(1.+.45*z),l,carrier,f,visible,fast)
        return los+refl+a,a,los,refl
