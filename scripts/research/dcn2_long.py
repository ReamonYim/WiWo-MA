"""Sparse post-freeze native scoring on a new complete vehicle trajectory."""

import argparse
from pathlib import Path
from time import perf_counter
import os

import numpy as np

from dcn2_capture import OUT, read, smoke_admission
from dcn2_device import Device
from dcn2_mechanics import CertifiedWorld, packet_rows
from nwt_cost_probe import solve
from pnwo_anchor_kernels import deployed
from pnwo_cir_capture import STUDY, compact
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, DynamicScenes
from wiwo_ma.neural_sim_v3.native import audit_host, digest, initialize_cuda, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor
from wiwo_ma.platform.config import ROOT
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target


def plan(out):
    output=out/"long-plan.json"
    if output.exists():
        return read(output)
    checkpoint=out/"model-composed"/"frozen.pt"
    assert digest(checkpoint)==read(checkpoint.parent/"fit.json")["checkpoint_sha256"]
    previous=read(STUDY/"plan.json")["groups"]
    source=dict(next(x for x in previous if x["id"]=="v3-00-pre_entry" and x["split"]=="development"))
    track=Path(source["route"]).with_name("car3.csv")
    route_hash=digest(ROOT/track)
    seen={x["route_sha256"] for x in previous}
    seen.update(row["item"]["route_sha256"] for row in read(DEFAULT_ROOT/"plan.json")["tasks"])
    assert route_hash not in seen,"Long evaluation must use a disjoint archived vehicle"
    source.update(route=str(track), route_sha256=route_hash,route_id="dcn2-frozen-long-car3")
    scenes=DynamicScenes(ASSETS,"full64")
    config=scenes.configuration(source)
    finish=int(config["timing"]["duration_s"]*100)//10
    ticks=10*np.linspace(10,finish-1,8,dtype=int)
    result=dict(item=source,ticks=ticks.tolist(),checkpoint_sha256=digest(checkpoint),
                learned_site="v3-00",sealed_prior_routes_untouched=True,
                policy="Causal small angle/translation targets at every 0.4 s; labels scored after freeze.")
    write_json(output,result)
    return result


def states(spec):
    scene=DynamicScenes(ASSETS,"full64")
    config=scene.configuration(spec["item"])
    world=CertifiedWorld(config,scene.vehicle)
    b=config["base_stations"][0]
    next_command=0
    current=0
    out={}
    for tick in spec["ticks"]:
        while current<tick:
            end=min(tick,next_command+40)
            cmd=[]
            if current==next_command:
                t=current*.01
                for i in (1,10):
                    cmd.append(constrained_target(config,b["id"],b["panels"][i]["id"],
                            [np.sin(t+i)*.003,0,0],[0,0,np.cos(t+i)*.004]))
            s=world.apply(cmd,end*.01)
            current=end
            if current==next_command+40:
                next_command=current
        out[str(tick)]=s
    return scene,config,out


def capture(out):
    spec=plan(out)
    scene,cfg,rows=states(spec)
    root=out/"long-native"
    root.mkdir(exist_ok=True)
    guard=smoke_admission()
    runtime=audit_host()
    assert runtime["runtime_versions"]==guard["versions"]
    variant=initialize_cuda(runtime)
    initial=perf_counter()
    engine=None
    result={}

    def check():
        if perf_counter()-initial>900 or (engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30):
            raise RuntimeError("Trajectory label collection limit")

    try:
        for k,state in rows.items():
            final=root/k
            if final.exists():
                proof=read(final/"receipt.json")
                assert digest(final/"channel.npz")==proof["CSI_sha256"]
                result[k]=proof
                continue
            native,inputs,_=compact(cfg,state,4)
            if engine is None:
                engine=NativeRT(native,check_budget=check)
                install_actor(engine,scene.vehicle,read(out/"materials.json"))
            else:
                engine.config=native
            folder=root/f".{k}-{os.getpid()}"
            meta,h=solve(engine,expand_parts(inputs,scene.vehicle,engine.actors),native,folder,True,check)
            assert h.shape==(40,1,64,64) and np.isfinite(h).all()
            write_json(folder/"state.json",state)
            write_json(folder/"receipt.json",meta)
            folder.rename(final)
            result[k]=meta
            print("long native",k,meta["solve_wall_s"],flush=True)
    finally:
        if engine:
            engine.close()
    write_json(root/"run.json",dict(variant=variant,visibility=os.environ["CUDA_VISIBLE_DEVICES"],
                                  states=result,wall_s=perf_counter()-initial,
                                  plan_sha256=digest(out/"long-plan.json")))


def score(out):
    spec=read(out/"long-plan.json")
    root=out/"long-native"
    model=out/"model-composed"/"frozen.pt"
    assert digest(model)==spec["checkpoint_sha256"]
    case=read(root/"run.json")
    assert digest(out/"long-plan.json")==case["plan_sha256"]
    frames=[]
    truth=[]
    for k in map(str,spec["ticks"]):
        path=root/k
        assert digest(path/"channel.npz")==case["states"][k]["CSI_sha256"]
        frames.append(read(path/"state.json"))
        with np.load(path/"channel.npz",allow_pickle=False) as f:
            truth.append(f["H"][:,0])
    with Device(out/"dataset",model,version=2,site=spec["learned_site"]) as worker:
        estimate=worker.query(packet_rows(frames),full=True)
    report=[]
    for s,y,h in zip(frames,truth,estimate,strict=True):
        report.append(dict(t=s["timestamp"],csi_nmse=float((abs(y-h)**2).sum()/(abs(y)**2).sum()),
                           native_rate=deployed(y,y),deployed_rate=deployed(y,h)))
    x=np.array(truth)
    true=np.diff(x,axis=0)
    pred=np.diff(estimate,axis=0)
    delta_error=(abs(true-pred)**2).sum((1,2,3))/(abs(true)**2).sum((1,2,3)).clip(1e-30)
    write_json(out/"long-evaluation.json",dict(cases=report,adjacent_sample_delta_nmse=delta_error,
                model_sha256=spec["checkpoint_sha256"],scope="Sparse labels across a distinct complete vehicle capture, same trained BS/UE site. This does not test native equivalence at every continuous tick."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("capture","score"))
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    {"capture":capture,"score":score}[a.op](a.out)
