"""Exhaust all vehicle faces independently of native paths and frozen face banks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn2_device import pose
from dcn4_actor import Reflector, jones_gain, rigid
from dcn4_city import digest, read, write_json
from ssnaes_v3_common import OUT, V4


def reflector(out,device):
    b=read(out/"plan.json")["radio"]
    f=(np.arange(64,dtype=float)-31.5)*b["subcarrier_spacing_hz"]
    return Reflector(V4/"actor-faces.npz",V4/"static-bvh.npz",device,b["carrier_hz"],f)


def selected(row, count):
    if row["kind"]=="fork" or row["split"]=="test" and row["id"].endswith("1"):
        return list(range(count))
    return [0,4,7,10,count-1]


@torch.inference_mode()
def exhaust(engine,x,chunk=384):
    """All 15,803 triangles; admit one finite stationary mode per exact plane group."""
    d=x["tx"].device
    results=[]
    found=[]
    seen=set()
    count=dict(faces=len(engine.triangles),passes_plane=0,passes_actor=0,passes_city=0)
    if not bool(x["present"][0]):
        return np.empty((0,4),int),[np.empty((0,m)) if m>1 else np.empty(0,dtype=c)
             for m,c in ((3,float),(3,float),(4,float),(1,complex),(1,float),(1,float))],count
    for a in range(0,len(engine.triangles),chunk):
        ids=torch.arange(a,min(a+chunk,len(engine.triangles)),device=d)
        hit,tx_local,rx_local,center,rotation,_,_=engine.local_rays(x,ids)
        index=(hit.inside & hit.image_valid & engine.admissible[ids]).nonzero()
        count["passes_plane"]+=len(index)
        if not len(index):
            continue
        _,u,t,k=index.T
        tx,rx,p=tx_local[0,0,t,0],rx_local[0,u,0,0],hit.point[0,u,t,k]
        mask=torch.ones(len(p),device=d,dtype=torch.bool)
        self_occluded=engine.self_mesh.blocked(tx,p,mask)|engine.self_mesh.blocked(p,rx,mask)
        count["passes_actor"]+=int((~self_occluded).sum())
        point=rigid(p,center[0,0,0,0],rotation[0,0,0,0],False)
        A,B=x["tx"][0,t],x["rx"][0,u]
        occluded=engine.city.blocked(A,point,~self_occluded)|engine.city.blocked(point,B,~self_occluded)
        ok=~self_occluded & ~occluded
        count["passes_city"]+=int(ok.sum())
        u,t,k,point,A,B=u[ok],t[ok],ids[k[ok]],point[ok],A[ok],B[ok]
        if len(u)==0:
            continue
        normal=engine.normal[k] @ rotation[0,0,0,0].T
        g,length,angle=jones_gain(A,point,B,normal,engine.laws[k],x["tx_r"][0,t],x["rx_r"][0,u],engine.carrier)
        tags=torch.stack((u,t,k,engine.plane[k]),-1).cpu().numpy()
        take=[]
        for m,(user,port,_,idx) in enumerate(tags):
            key=tuple(map(int,(user,port,idx)))
            if key not in seen:
                seen.add(key)
                take.append(m)
        if not take:
            continue
        q=torch.as_tensor(take,device=d)
        found.append(tags[take])
        results.append([a[q].cpu().numpy() for a in (point,normal,engine.laws[k],g,length,angle)])
    if results:
        terms=[np.concatenate(items) for items in zip(*results,strict=True)]
        return np.concatenate(found),terms,count
    return np.empty((0,4),int),[np.empty((0,m)) if m>1 else np.empty(0,dtype=c)
             for m,c in ((3,float),(3,float),(4,float),(1,complex),(1,float),(1,float))],count


def analyze(out,lane,lanes):
    root=out/"all-actor"
    root.mkdir(exist_ok=True)
    plan=read(out/"plan.json")
    device=torch.device("cuda:0")
    mesh=reflector(out,device)
    assignments=[(r,i) for r in plan["trajectories"] for i in selected(r,r["frames"])][lane::lanes]
    writer=ThreadPoolExecutor(max_workers=1)
    previous=None
    packets={}
    for r,i in assignments:
        ident=r["id"]
        location=root/ident
        location.mkdir(exist_ok=True)
        tag=location/f"{i:03d}.json"
        if tag.exists():
            proof=read(tag)
            assert digest(tag.with_suffix(".npz"))==proof["sha256"] and proof["plan_sha256"]==r["sha256"]
            continue
        if ident not in packets:
            p=out/"packets"/f"{ident}.npy"
            q=read(p.with_suffix(".json"))
            assert q["sha256"]==digest(p) and q["plan_sha256"]==r["sha256"]
            packets[ident]=np.load(p,allow_pickle=False)
        x=torch.as_tensor(packets[ident][i:i+1],device=device)
        started=perf_counter()
        ids,terms,diagnostic=exhaust(mesh,pose(x))
        elapsed=perf_counter()-started
        if previous:
            previous.result()
        previous=writer.submit(store,tag,ids,terms,diagnostic,r["sha256"],elapsed)
        print(ident,i,len(ids),round(elapsed,2),flush=True)
    if previous:
        previous.result()
    writer.shutdown()


def store(tag,ids,terms,diagnostic,plan_sha,elapsed):
    path=tag.with_suffix(".npz")
    tmp=path.with_name(f".{path.name}")
    with tmp.open("wb") as f:
        np.savez_compressed(f,identity=ids,**dict(zip(("point","normal","material","gain","length","angle"),terms,strict=True)))
    tmp.replace(path)
    write_json(tag,dict(sha256=digest(path),plan_sha256=plan_sha,modes=len(ids),geometry=diagnostic,seconds=elapsed,
                         scope="Exact finite physical search over all vehicle triangles. No raw-native candidate input."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--lane",type=int,required=True)
    p.add_argument("--lanes",type=int,default=2)
    a=p.parse_args()
    analyze(a.out,a.lane,a.lanes)
