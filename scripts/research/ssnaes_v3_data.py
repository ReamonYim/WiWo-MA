"""Freeze continuous recovery windows and same-start physical branches."""

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import os
from pathlib import Path
from time import perf_counter, process_time, time_ns

import numpy as np

from dcn2_capture import physical_hash, smoke_admission
from dcn2_mechanics import packet_rows
from dcn4_city import digest, read, write_json
from dcn4_mechanics import MobilityWorld
from nwt_cost_probe import solve
from pnwo_cir_capture import STUDY, compact
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from ssnaes_capture import verified
from ssnaes_v2_data import pose_command, protect
from ssnaes_v3_common import OUT, ROOT, V1, V2, V4
from wiwo_ma.platform.config import fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.storage import encode
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials

STEP=.01


def acquire(out,lane):
    """Persist each atomic solve, including after an interrupted worker process."""
    manifest=out/"plan.json"
    plan=read(manifest)
    sha=digest(manifest)
    tasks=plan["lanes"][lane]
    specimens={v["id"]:v for v in plan["trajectories"]}
    dst=out/"native"/f"lane-{lane}"
    dst.mkdir(parents=True,exist_ok=True)
    run=dst/"run.json"
    rows=[]
    stored={}
    engine=None
    begin=perf_counter()
    cpu=process_time()
    failure=None
    with (dst/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if run.exists() and read(run)["completed"]:
            receipt=read(run)
            assert receipt["plan_sha256"]==sha and len(receipt["records"])==len(tasks)
            for spec,existing in zip(tasks,receipt["records"],strict=True):
                assert digest(dst/spec["id"]/f"{spec['index']:03d}-{spec['budget']}"/"receipt.json")==existing["receipt_sha256"]
            return
        guard=smoke_admission()
        host=audit_host()
        assert host["runtime_versions"]==guard["versions"]
        variant=initialize_cuda(host)
        scene=DynamicScenes(ASSETS,"full64")
        materials=part_materials(read(ASSETS/"vehicle-receipt.json"),plan["radio"]["carrier_hz"],"nominal")

        def check():
            if engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30:
                raise RuntimeError("24 GiB native allocator limit")

        try:
            last=None
            for job in tasks:
                name,i,budget=(job[k] for k in ("id","index","budget"))
                tag=specimens[name]["sha256"]
                if name not in stored:
                    source=out/"plans"/f"{name}.json"
                    assert digest(source)==tag
                    stored[name]=read(source)
                record=stored[name]
                frame=record["frames"][i]
                key=physical_hash(frame["physical"])
                assert key==frame["state_sha256"]
                parent=dst/name
                parent.mkdir(exist_ok=True)
                final=parent/f"{i:03d}-{budget}"
                receipt=final/"receipt.json"
                if final.exists():
                    r=read(receipt)
                    verified(final,r,key,tag)
                else:
                    config=deepcopy(record["config"])
                    config["rt"]["samples_per_src"]=budget
                    native,live,ports=compact(config,frame["physical"],4)
                    assert len(ports)==64 and native["rt"]["seed"]==42
                    if last!=name:
                        scene.configuration(record["item"])
                        last=name
                    if engine is None:
                        engine=NativeRT(native,check_budget=check)
                        install_actor(engine,scene.vehicle,materials)
                    engine.config=native
                    for obj in live["actors"]:
                        for k in ("position_m","rotation_matrix"):
                            obj[k]=np.asarray(obj[k],np.float64)
                    pending=parent/f".{final.name}-{time_ns()}"
                    r,y=solve(engine,expand_parts(live,scene.vehicle,engine.actors),native,pending,True,check)
                    assert y.shape==(40,1,64,64) and np.isfinite(y).all()
                    r.update(physical_sha256=key,plan_sha256=tag,config_sha256=fingerprint(native),budget=budget)
                    write_json(pending/"receipt.json",r)
                    pending.rename(final)
                    print(name,i,budget,round(r["solve_wall_s"],3),flush=True)
                rows.append(dict(**job,receipt_sha256=digest(receipt),seconds=r["solve_wall_s"]))
        except BaseException as exc:
            failure=repr(exc)
            raise
        finally:
            if engine is not None:
                engine.close()
            status=dict(completed=len(rows)==len(tasks),failed=failure,gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                plan_sha256=sha,native_source_sha256=guard["native_rt_sha256"],variant=variant,
                wall_s=perf_counter()-begin,process_cpu_s=process_time()-cpu,records=rows)
            if failure:
                write_json(dst/f"failure-{time_ns()}.json",status)
            write_json(run,status)


def verify_history(out):
    final=out/"baseline-integrity-v3.json"
    if final.exists():
        return
    protect(out)
    source=read(V2/"study-receipt.json")
    for directory,section in ((V2,"artifacts"),(ROOT,"source")):
        for relative,sha in source[section].items():
            assert digest(directory/relative)==sha,relative
    for name,spec in read(V2/"fit/frozen.json")["models"].items():
        assert digest(V2/"fit"/f"{name}.pt")==spec["sha256"],name
    seen=0
    for folder in (V2/"native",V2/"long"):
        for lane in folder.glob("lane-*/run.json"):
            assert read(lane)["completed"],lane
        for path in folder.glob("lane-*/**/receipt.json"):
            row=read(path)
            verified(path.parent,row,row["physical_sha256"],row["plan_sha256"])
            seen+=1
    assert seen==215
    cert=read(V2/"certification-gate.json")
    for name,row in cert["certified_receipts"].items():
        p=V2/"certified"/f"{name}.json"
        assert digest(p)==row["json_sha256"] and digest(p.with_suffix(".npz"))==row["arrays"]
        for i,v in enumerate(read(p)["frames"]):
            if "rays_sha256" in v:
                assert digest(p.with_name(f"{name}-rays")/f"{i:03d}.npz")==v["rays_sha256"]
    write_json(final,dict(V1_receipt_sha256=digest(V1/"study-receipt.json"),
        V2_receipt_sha256=digest(V2/"study-receipt.json"),V2_sources=len(source["source"]),
        V2_artifacts=len(source["artifacts"]),V2_native_verified=seen,V2_certified_trajectories=len(cert["certified_receipts"]),
        preservation="Older sealed routes excluded from scenario and label selection."))


def make_config(item, center, moving, seed):
    scene=DynamicScenes(ASSETS,"full64")
    cfg=scene.configuration(item)
    if moving:
        t=cfg["timing"]["duration_s"]
        for j,amp in ((0,.006),(1,.017),(4,.003)):
            u=cfg["users"][j]
            p=np.asarray(u["position_m"])
            sign=(-1)**(seed+j)
            drift=np.array([amp,sign*.40*amp,0])
            u["trajectory"]=[dict(time_s=float(k),position_m=(p+weight*drift).tolist(),
                                   orientation_deg=u["orientation_deg"])
                             for k,weight in ((0.,0.),(center*STEP-1.2,0.),(center*STEP+.2,1.),
                                              (center*STEP+2.0,-1.),(t,0.))]
    cfg=validate(cfg)
    return scene,cfg


def records(item,site,fold,tag,center,role,moving,mechanical,review):
    scene,cfg=make_config(item,center,moving,int(tag[-1]))
    world=MobilityWorld(cfg,scene.vehicle)
    first=center-6
    lead=(first//10-4)*10
    world.advance_to(lead*STEP)
    command=[pose_command(cfg,i,.0024*(-1)**i,.11*(-1)**i) for i in (1,6,10,15)] if mechanical else []
    world.apply(command,first*STEP)
    initial=encode(world.snapshot())
    rows=[]
    cmds=[]
    for offset in range(15):
        tick=first+offset
        action=[]
        if offset and mechanical and (tick-1)%10==0:
            action=[pose_command(cfg,i,.0031*(-1)**i,-.19*(-1)**i) for i in (1,6,10,15)]
            cmds.append(dict(tick=tick,commands=action))
        if offset:
            world.apply(action,tick*STEP,packet=True)
        state=world.state()
        rows.append(dict(tick=tick,role=role,physical=state,controller=encode(world.snapshot()),
                         state_sha256=physical_hash(state),budget200=bool(review and offset in (4,7,10))))
    return dict(id=tag,site=site,split=fold,kind="event",item=item,config=cfg,anchor=initial,
                commands=cmds,frames=rows,integration_dt_s=STEP,vehicle_speed_scale=1.,
                user_motion=moving,mechanical_motion=mechanical)


def forks(item,site,center,tag):
    scene,cfg=make_config(item,center,True,7)
    world=MobilityWorld(cfg,scene.vehicle)
    start=center-40
    world.advance_to(start*STEP)
    snap=world.snapshot()
    commands=[]
    frames=[]
    packets=[]
    for quality in (0,-1,.5,1):
        world.restore(snap)
        outputs=[world.state()]
        action=[pose_command(cfg,i,quality*.009*(-1)**i,quality*.62*(-1)**i)
                for i in (1,6,10,15)] if quality else []
        for k in range(40):
            outputs.append(world.apply(action if not k else [],(start+k+1)*STEP))
        v=outputs[-1]
        frames.append(dict(tick=center,role=f"fork-{quality}",physical=v,controller=encode(world.snapshot()),
                           state_sha256=physical_hash(v),budget200=True))
        packets.append(packet_rows(outputs))
        commands.append(action)
    return dict(id=tag,site=site,split="test",kind="fork",item=item,config=cfg,anchor=encode(snap),
                frames=frames,commands=commands,integration_dt_s=STEP,vehicle_speed_scale=1.),np.stack(packets)


def pack_geometry(out):
    folder=out/"packets"
    folder.mkdir(exist_ok=True)
    for row in read(out/"plan.json")["trajectories"]:
        name=row["id"]
        source=out/"plans"/f"{name}.json"
        assert digest(source)==row["sha256"]
        target=folder/f"{name}.npy"
        proof=target.with_suffix(".json")
        if proof.exists():
            assert read(proof)==dict(sha256=digest(target),plan_sha256=row["sha256"])
            continue
        tmp=target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f,packet_rows([frame["physical"] for frame in read(source)["frames"]]),allow_pickle=False)
        tmp.replace(target)
        write_json(proof,dict(sha256=digest(target),plan_sha256=row["sha256"]))


def make_plan(out):
    manifest=out/"plan.json"
    if manifest.exists():
        return
    verify_history(out)
    stage=out/"plans"
    stage.mkdir(exist_ok=True)
    src=read(STUDY/"plan.json")
    group={(x["route_id"],x["event"]):x for x in src["groups"] if x["split"]!="blind"}
    v4=read(V4/"holdout-plan.json")
    observed=v4["geometric_witness"]
    final=[]
    for index,(site,fold) in enumerate((("v3-00","train"),("v3-01","train"),("v3-02","validation"),("v3-03","test"))):
        for variant,kind in enumerate(("pre_entry","pre_exit")):
            item=group[site,kind]
            final.append(records(item,site,fold,f"episode-{index}{variant}",item["tick"]+3,
                                 "enter" if not variant else "recover",bool(variant or index==3),bool(variant),
                                 site in ("v3-00","v3-03") and bool(variant)))
    item=v4["item"]
    for i,(value,role) in enumerate(((min(observed),"enter"),(max(observed),"recover"))):
        final.append(records(item,"v3-00","test",f"episode-4{i}",round(value/STEP),role,bool(i),bool(i),bool(i)))
    for label,item,site,t in (("fork-03",group["v3-03","pre_exit"],"v3-03",689),
                              ("fork-04",v4["item"],"v3-00",round(max(observed)/STEP)+2)):
        desc,packet=forks(item,site,t,label)
        final.append(desc)
        np.savez_compressed(stage/f"{label}-packets.npz",packets=packet)
        desc["fork_packets_sha256"]=digest(stage/f"{label}-packets.npz")
    lanes=[[] for _ in range(4)]
    costs=[0.]*4
    rows=[]
    for x in final:
        key=x["id"]
        f=stage/f"{key}.json"
        write_json(f,x)
        rows.append(dict(id=key,sha256=digest(f),site=x["site"],kind=x["kind"],split=x["split"],
                         frames=len(x["frames"]),route_sha256=x["item"]["route_sha256"],
                         config_sha256=fingerprint(x["config"])))
        for i,frame in enumerate(x["frames"]):
            if not i:
                print(key,i,frame["tick"],flush=True)
            for budget in ((100000,200000) if frame["budget200"] else (100000,)):
                g=min(range(4),key=costs.__getitem__)
                lanes[g].append(dict(id=key,index=i,budget=budget))
                costs[g]+=1.16 if budget==200000 else 1.
    write_json(manifest,dict(trajectories=rows,lanes=lanes,step_s=STEP,raw_seed=42,radio=final[0]["config"]["radio"],
        counts_by_budget=Counter(str(x["budget"]) for l in lanes for x in l),site_scope="Known Full64 Town02 assets",
        split="Two train routes, one validation route, two whole-route test groups. Unused old sealed routes held out.",
        source_plan_sha256=digest(STUDY/"plan.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("verify","freeze","capture","pack"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--lane",type=int,choices=range(4))
    a=p.parse_args()
    if a.op=="capture":
        if a.lane is None:
            p.error("capture needs --lane")
        acquire(a.out,a.lane)
    else:
        {"verify":verify_history,"freeze":make_plan,"pack":pack_geometry}[a.op](a.out)
