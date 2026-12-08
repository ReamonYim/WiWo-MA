"""Measure exact sparse polarization calculation after first-order admission."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from dcn2_device import pose
from dcn4_actor import jones_gain, rigid
from dcn4_city import read, write_json
from ssnaes_v2_field import geometry_packets
from ssnaes_v2_numeric import precise_spectrum, timed
from ssnaes_v3_common import OUT
from ssnaes_v3_field import Evolution


def sparse(x,r,table):
    ids,plane,n_plane=table
    hit,a,b,center,rotation,tx,rx=r.local_rays(x,ids)
    p=hit.point
    enabled=hit.image_valid&hit.inside&r.admissible[ids]&x["present"][:,None,None,None]
    clear=enabled&~r.self_mesh.blocked(a,p,enabled)&~r.self_mesh.blocked(p,b,enabled)
    z=rigid(p,center,rotation,False)
    valid=clear&~r.city.blocked(tx,z,clear)&~r.city.blocked(z,rx,clear)
    count=len(ids)
    index=torch.arange(count,device=ids.device).expand_as(valid)
    groups=plane.expand_as(index)
    first=torch.full((*valid.shape[:-1],n_plane),count,dtype=index.dtype,device=index.device)
    first.scatter_reduce_(-1,groups,torch.where(valid,index,count),"amin",include_self=True)
    valid=valid&(first.gather(-1,groups)==index)
    frame,user,port,face=torch.nonzero(valid,as_tuple=True)
    j=ids[face]
    matrix=x["actor_r"][frame]
    normal=(r.normal[j,None]@matrix.transpose(-2,-1))[:,0]
    gain,length,_=jones_gain(x["tx"][frame,port],z[frame,user,port,face],x["rx"][frame,user],normal,
                         r.laws[j],x["tx_r"][frame,port],x["rx_r"][frame,user],r.carrier)
    amplitude=torch.zeros_like(valid,dtype=torch.complex128)
    distance=torch.zeros_like(valid,dtype=torch.float64)
    amplitude[frame,user,port,face]=gain
    distance[frame,user,port,face]=length
    return precise_spectrum(amplitude,distance,r.carrier,r.offsets),valid


@torch.inference_mode()
def audit(out):
    result=out/"actor-sparsity-diagnostic.json"
    if result.exists():
        return
    d=torch.device("cuda:0")
    rows=[]
    for r in read(out/"plan.json")["trajectories"]:
        if r["split"]!="validation":
            continue
        e=Evolution(out,r["site"],d)
        a=e.reflector
        for i,p in enumerate(geometry_packets(out,r)[[0,7,14]]):
            x=pose(torch.as_tensor(p[None],device=d))

            def exact():
                g,l,_,mask=a.dense(x,*e.table)
                return precise_spectrum(g,l,a.carrier,a.offsets),mask

            h,m=exact()
            y,n=sparse(x,a,e.table)
            error=float(abs(h-y).max())
            torch.testing.assert_close(m,n)
            assert error<=2.e-9
            rows.append(dict(id=r["id"],sample=(0,7,14)[i],admitted=int(n.sum()),max_abs=error,
                dense_eager=timed(exact,40),sparse_eager=timed(lambda:sparse(x,a,e.table),40)))
    write_json(result,dict(profile="Eager GPU first-order finite support + Jones + Full64 first-order coherent readout. No graph capture because dynamic compaction synchronizes.",
        device=torch.cuda.get_device_name(d),measurements=rows,threshold=2.e-9))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    audit(p.parse_args().out)
