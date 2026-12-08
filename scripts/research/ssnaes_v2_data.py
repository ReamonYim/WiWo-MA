"""Freeze real Full64 V2 diagnostic trajectories and acquire independent native shards."""

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import os
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np

from dcn2_capture import physical_hash, smoke_admission
from dcn4_city import ROOT, V3, digest, read, write_json
from dcn4_mechanics import MobilityWorld
from nwt_cost_probe import solve
from pnwo_cir_capture import STUDY, compact
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from ssnaes_capture import verified
from ssnaes_domain import FixedTrack, STEP, V4
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.storage import encode


OUT = ROOT / "artifacts/scene_specific_action_evolution_v2"
OLD = ROOT / "artifacts/scene_specific_action_evolution_v1"
SCALES = (128, 64, 32, 16, 8, 4)


def protect(out):
    out.mkdir(exist_ok=True, parents=True)
    receipt = OLD / "study-receipt.json"
    source = read(receipt)
    for directory, name in ((OLD, "outputs"), (ROOT, "code")):
        for file, expected in source[name].items():
            assert digest(directory / file) == expected, file
    for fold in (OLD / "native").glob("lane-*/run.json"):
        lane = read(fold)
        assert lane["status"] == "completed"
        for episode, rows in lane["episodes"].items():
            for key, row in rows.items():
                verified(fold.parent / episode / key, row, row["physical_sha256"], row["plan_sha256"])
    for fold in (OLD / "long-holdout", OLD / "strong-actor-probe"):
        for f in fold.glob("**/receipt.json"):
            row = read(f)
            assert digest(f.parent / "channel.npz") == row["CSI_sha256"]
            for path, proof in row["paths"].items():
                assert digest(f.parent / path) == proof["sha256"]
    previous = read(V4 / "study-receipt.json")
    assert digest(V4 / "study-receipt.json") == source["historical_v4_receipt_sha256"]
    for section, directory in (("hashes",V4),("sources",ROOT / "scripts/research")):
        for file, expected in previous[section].items():
            assert digest(directory / file) == expected, file
    write_json(out / "baseline-integrity.json",dict(v1_sha256=digest(receipt), outputs=len(source["outputs"]),
        sources=len(source["code"]), complete_v1_raw_solves=source["data"]["total_new_native_solves"],
        v4_sha256=digest(V4 / "study-receipt.json")))


def sample(world, role, *, review=False):
    physical = world.state()
    return dict(tick=world.tick,role=role,physical=physical,state_sha256=physical_hash(physical),budget200=review)


def pose_command(cfg, panel, dx, yaw):
    bs, = cfg["base_stations"]
    return constrained_target(cfg,bs["id"],bs["panels"][panel]["id"],[dx,0,0],[0,0,np.deg2rad(yaw)])


def micro(witness, identity, split, turn):
    scene = DynamicScenes(ASSETS, "full64")
    cfg = scene.configuration(witness["item"])
    for u in cfg["users"]:
        u["position_m"] = (np.asarray(u["position_m"]) + [*witness["shift_m"],0]).tolist()
    cfg = validate(cfg)
    t = 100
    scene.vehicle.track = FixedTrack(scene.vehicle.track,witness["item"]["tick"]*STEP)
    world = MobilityWorld(cfg,scene.vehicle)
    world.advance_to((t-75)*STEP)
    dx,yaw = witness["base_mm"]*.001,witness["base_yaw"]
    base = [pose_command(cfg,i,dx*(-1)**i,yaw*(-1)**i) for i in range(16)]
    world.apply(base,t*STEP)
    initial = world.state()
    start = encode(world.snapshot())
    timeline = []
    frames = [sample(world,"initial",review=True)]
    wavelength = 299792458./cfg["radio"]["carrier_hz"]

    def leg(goal, steps, role, *, inspect_at=(), review=False):
        for j in range(1,steps+1):
            cmd = [goal] if j==1 and goal else []
            instant = (world.tick+1)*STEP
            world.apply(cmd,instant,packet=True)
            if cmd:
                timeline.append(dict(tick=world.tick,commands=cmd))
            if j in inspect_at:
                frames.append(sample(world,f"{role}-inflight",review=review))
        frames.append(sample(world,role,review=review))

    for divisor in SCALES:
        chosen = 14 if not turn else (14 if turn == 1 else 10)
        sign = (-1)**chosen
        step = wavelength/divisor
        target = pose_command(cfg,chosen,dx*sign+step,yaw*sign)
        if divisor == 32 and turn == 1:
            midpoint = pose_command(cfg,chosen,dx*sign+.5*step,yaw*sign)
            leg(midpoint,45,"slow-approach")
        leg(target,66,f"translation-lambda-{divisor}",inspect_at=(9,) if divisor==128 else (),
            review=turn==0 or divisor in (64,8))
        assert all(p["completed"] for p in frames[-1]["physical"]["mechanics"])
        leg(base[chosen],66,f"return-lambda-{divisor}",review=turn==0 and divisor in (128,4))
        for field in ("tx_port_positions","tx_port_orientations_rad","rx_port_positions","rx_port_orientations_rad"):
            np.testing.assert_array_equal(frames[-1]["physical"][field],initial[field])
    chosen=14 if turn<2 else 10
    sign=(-1)**chosen
    leg(pose_command(cfg,chosen,dx*sign,yaw*sign+.35),55,"rotation",review=turn==0)
    leg(pose_command(cfg,chosen,dx*sign+wavelength/32,yaw*sign-.35),60,"joint")
    leg(base[chosen],65,"closure",review=turn==0)
    leg(None,10,"hold-repeat")
    for f in frames[1:]:
        f["max_tx_shift_m"] = float(np.linalg.norm(np.asarray(f["physical"]["tx_port_positions"])-
                                                     initial["tx_port_positions"],axis=-1).max())
    return dict(id=identity, split=split, kind="micro", site=witness["site"], item=witness["item"], config=cfg,
                anchor=start,commands=timeline,frames=frames, integration_dt_s=STEP,
                first_original_witness=witness["group"], mechanical_only=True)


def event(items, site, split, variant):
    witness = items[site,"pre_entry"]
    scene = DynamicScenes(ASSETS,"full64")
    cfg = scene.configuration(witness)
    start_event = "pre_entry" if not variant else "pre_exit"
    middle = items[site,start_event]["tick"]
    if variant:
        for index, amplitude in ((0,.009),(1,.021),(4,.005)):
            user=cfg["users"][index]
            p=np.asarray(user["position_m"])
            user["trajectory"]=[
                dict(time_s=float(t),position_m=(p+[amplitude*a,amplitude*a/2,0]).tolist(),
                     orientation_deg=user["orientation_deg"])
                for t,a in zip((0., middle*STEP-1.2, middle*STEP+.2, middle*STEP+2.0, cfg["timing"]["duration_s"]),
                               (0.,0.,1.,-1.,0.),strict=True)
            ]
    cfg=validate(cfg)
    w=MobilityWorld(cfg,scene.vehicle)
    # Sample both sides of the known witness transition, and include four
    # consecutive integration ticks around the expected boundary.
    windows = (-18,-12,-7,-3,-2,-1,0,1,2,5,9,14,21,28)
    t0=middle+min(windows)
    w.advance_to(t0*STEP)
    initial=encode(w.snapshot())
    frames=[sample(w,"pre-event")]
    timeline=[]
    for j in range(1,max(windows)-min(windows)+1):
        tick=t0+j
        offset=tick-middle
        cmd = []
        if variant and j in (1,21):
            side = 1 if j==1 else -1
            cmd=[pose_command(cfg,i,side*.003*(-1)**i,.44*side) for i in (1,6,10,15)]
            timeline.append(dict(tick=tick,commands=cmd))
        w.apply(cmd,tick*STEP,packet=True)
        if offset in windows:
            frames.append(sample(w,f"{start_event}:{offset:+d}",review=offset in (-2,0,2) and site in ("v3-00","v3-03")))
    return dict(id=f"event-{site[-2:]}-{variant}",split=split,site=site,kind="event",item=witness,config=cfg,
                anchor=initial,commands=timeline,frames=frames,integration_dt_s=STEP,vehicle_speed_scale=1.,
                user_motion=bool(variant))


def freeze(out):
    final=out/"plan.json"
    if final.exists():
        return
    assert (out/"baseline-integrity.json").exists()
    template={(g["route_id"],g["event"]):g for g in read(STUDY/"plan.json")["groups"] if g["split"]!="blind"}
    by_name={g["group"]:g for home in (V3,V4) for g in read(home/"plan.json")["groups"]}
    out.joinpath("plans").mkdir(parents=True,exist_ok=True)
    plans=[]
    for j,(name,split) in enumerate((("cert-15","diagnostic"),("space-14","diagnostic"),("space-12","diagnostic"))):
        plans.append(micro(by_name[name],f"micro-{name}",split,j))
        print(plans[-1]["id"],len(plans[-1]["frames"]),flush=True)
    for i,split in enumerate(("train","train","validation","test")):
        for variant in (0,1):
            plans.append(event(template,f"v3-{i:02d}",split,variant))
            print(plans[-1]["id"],len(plans[-1]["frames"]),flush=True)
    manifest=[]
    lanes=[[] for _ in range(4)]
    costs=[0]*4
    for p in plans:
        n=len(p["frames"])
        identifier=p["id"]
        path=out/"plans"/f"{identifier}.json"
        write_json(path,p)
        manifest.append(dict(id=identifier,sha256=digest(path),site=p["site"],kind=p["kind"],split=p["split"],
                             frames=n,route_sha256=p["item"]["route_sha256"],config_sha256=fingerprint(p["config"])))
        for j,f in enumerate(p["frames"]):
            for budget in ((100000,200000) if f["budget200"] else (100000,)):
                lane=min(range(4),key=costs.__getitem__)
                lanes[lane].append(dict(id=identifier,index=j,budget=budget))
                costs[lane]+=1.16 if budget==200000 else 1
    count=Counter(str(a["budget"]) for lane in lanes for a in lane)
    write_json(final,dict(trajectories=manifest,lanes=lanes,counts_by_budget=count,
        v1_domain_sha256=digest(OLD/"scenario-domain.json"),source_plan_sha256=digest(STUDY/"plan.json"),
        coverage="Whole-route event hold-out. Three separate mechanical diagnosis tracks excluded from fitting.",
        step_s=STEP,raw_seed=42,radio=plants_radio(plans[0])))


def plants_radio(plan):
    return plan["config"]["radio"]


def acquire(out, lane):
    bundle=out/"plan.json"
    plan=read(bundle)
    trajectories={v["id"]:v for v in plan["trajectories"]}
    tasks=plan["lanes"][lane]
    target=out/"native"/f"lane-{lane}"
    target.mkdir(exist_ok=True,parents=True)
    evidence=target/"run.json"
    started=perf_counter()
    records=[]
    engine=None
    old_scene=None
    success=False
    err=None

    def check():
        if perf_counter()-started>3900 or engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30:
            raise RuntimeError("V2 native elapsed or 24 GiB allocator limit")

    with (target/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if evidence.exists() and read(evidence)["completed"]:
            saved=read(evidence)
            assert saved["plan_sha256"]==digest(bundle) and len(saved["records"])==len(tasks)
            for task, row in zip(tasks,saved["records"],strict=True):
                assert all(task[key]==row[key] for key in task)
                p=target/task["id"]/f"{task['index']:03d}-{task['budget']}"/"receipt.json"
                assert digest(p)==row["receipt_sha256"]
            return
        guard=smoke_admission()
        host=audit_host()
        assert host["runtime_versions"]==guard["versions"]
        variant=initialize_cuda(host)
        scene=DynamicScenes(ASSETS,"full64")
        materials=part_materials(read(ASSETS/"vehicle-receipt.json"),plan["radio"]["carrier_hz"],"nominal")
        cached={}
        try:
            for task in tasks:
                check()
                ident,index,budget=(task[x] for x in ("id","index","budget"))
                stamp=trajectories[ident]
                if ident not in cached:
                    fp=out/"plans"/f"{ident}.json"
                    assert digest(fp)==stamp["sha256"]
                    cached[ident]=read(fp)
                route=cached[ident]
                frame=route["frames"][index]
                assert frame["state_sha256"]==physical_hash(frame["physical"])
                folder=target/ident
                folder.mkdir(exist_ok=True)
                tag=f"{index:03d}-{budget}"
                dest=folder/tag
                if dest.exists():
                    r=read(dest/"receipt.json")
                    verified(dest,r,frame["state_sha256"],stamp["sha256"])
                else:
                    config=deepcopy(route["config"])
                    config["rt"]["samples_per_src"]=budget
                    native,state,ports=compact(config,frame["physical"],4)
                    assert len(ports)==64 and native["rt"]["seed"]==42
                    if old_scene!=ident:
                        scene.configuration(route["item"])
                        old_scene=ident
                    if engine is None:
                        engine=NativeRT(native,check_budget=check)
                        install_actor(engine,scene.vehicle,materials)
                    engine.config=native
                    for actor in state["actors"]:
                        for key in ("position_m","rotation_matrix"):
                            actor[key]=np.asarray(actor[key],np.float64)
                    state=expand_parts(state,scene.vehicle,engine.actors)
                    temp=folder/f".{tag}-{time_ns()}"
                    r,h=solve(engine,state,native,temp,True,check)
                    assert h.shape==(40,1,64,64) and np.isfinite(h).all()
                    r.update(physical_sha256=frame["state_sha256"], plan_sha256=stamp["sha256"],
                             config_sha256=fingerprint(native),budget=budget)
                    write_json(temp/"receipt.json",r)
                    temp.rename(dest)
                    print(ident,index,budget,round(r["solve_wall_s"],3),flush=True)
                records.append(dict(**task,receipt_sha256=digest(dest/"receipt.json"),seconds=r["solve_wall_s"]))
            success=True
        except BaseException as exc:
            err=repr(exc)
            raise
        finally:
            if engine:
                engine.close()
            write_json(evidence,dict(completed=success,failed=err,gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                plan_sha256=digest(bundle),native_source_sha256=guard["native_rt_sha256"],variant=variant,
                wall_s=perf_counter()-started,records=records))


def locations(out, identity):
    return {p.name:p for p in out.glob(f"native/lane-*/{identity}/[0-9]*/")}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op",choices=("protect","freeze","capture"))
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--lane",type=int,choices=range(4))
    a=parser.parse_args()
    if a.op=="capture":
        if a.lane is None:
            parser.error("capture requires --lane")
        acquire(a.out,a.lane)
    else:
        (protect if a.op=="protect" else freeze)(a.out)
