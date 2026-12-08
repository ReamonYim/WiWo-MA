"""Freeze split-safe Town02 anchor pairs and execute a bounded native HDF5 shard."""
import argparse
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import shutil
import time

import h5py
import numpy as np

from nwt_array_diagnostic import scenarios
from nwt_native_results import admitted_run, load_json
from wiwo_ma.neural_sim_v2.town import Track, TownWorld, Vehicle
from wiwo_ma.neural_sim_v3.native import audit_host, digest, initialize_cuda, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import ROOT, fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.polarized_paths import reconstruct_cfr
from wiwo_ma.platform.storage import plain

SPLITS = {"train":("Straight 1","Straight 2","Corner 1","Corner 2"),
          "validation":("Straight 3",), "test":("Corner 3",)}
COHORTS = ("global","local_actions","vehicle_motion","visibility_event")


def freeze(args):
    archive=load_json(args.routes)
    verified={r["id"]:r for r in archive["records"] if r.get("geometric_clear_blocked_clear_candidates")}
    counts=[args.groups*7//10,args.groups*15//100]
    counts.append(args.groups-sum(counts))
    if min(counts)<1:
        raise ValueError("At least one group per split required")
    rng=np.random.default_rng(args.seed)
    groups=[]
    for (split,ids),count in zip(SPLITS.items(),counts):
        for index in range(count):
            gid=f"{split}-{index:06d}"
            road=verified[ids[index%len(ids)]]
            sites=road["geometric_clear_blocked_clear_candidates"]
            site=sites[int(rng.integers(len(sites)))]
            cohort=COHORTS[(index//len(ids)+index%len(ids))%len(COHORTS)]
            tick=site["tick"]+(0 if cohort in ("visibility_event","local_actions") else int(rng.choice((-45,45))))
            yaw=float(rng.uniform(-2.5,2.5))
            amplitude=float(rng.uniform(.001,.005)) if cohort=="global" else .0005
            groups.append(dict(id=gid,split=split,cohort=cohort,route=road["path"],route_sha256=road["sha256"],
                               tick=max(36,tick),witness=site,rx_jitter_m=float(rng.uniform(-.18,.18)),
                               anchor_orientation_deg=yaw, amplitude_m=amplitude,
                               anchor_translation_m=float(rng.uniform(-.003,.003)),
                               yaw_step_deg=.05 if cohort=="local_actions" else float(rng.uniform(.15,.55)),
                               pair_members=["control","positive","negative","yaw_plus","yaw_minus","combined"],
                               capture_policy="all" if cohort=="visibility_event" else "anchor"))
    with args.out.open("x") as stream:
        json.dump(dict(schema="wiwo-nwt-corpus-1",seed=args.seed,scale=args.scale,
                       route_inventory_sha256=digest(args.routes),splits=SPLITS,length=len(groups),
                       reproducibility="No CSI or SDK paths used to select any group",groups=groups),stream,indent=2)
        stream.write("\n")


class Scenes:
    def __init__(self,assets,scale):
        self.vehicle=Vehicle(assets/"vehicle-receipt.json")
        self.base=scenarios(assets)[scale]
        self.scale=scale

    @lru_cache(maxsize=8)
    def track(self,path,sha):
        if digest(ROOT/path)!=sha:
            raise ValueError("Trajectory changed since plan")
        return Track(ROOT/path,self.vehicle.size[2]/2)

    def group(self,item):
        cfg=deepcopy(self.base)
        track=self.track(item["route"],item["route_sha256"])
        self.vehicle.track=track
        t=item["tick"]/100
        if not 0<t<track.timestamps[-1]:
            raise ValueError("Query is outside the verified trajectory")
        cfg["timing"]["duration_s"]=np.floor(track.timestamps[-1]/.1)*.1
        actor=cfg["actors"][0]
        events=[]
        for tt in (0.,cfg["timing"]["duration_s"]):
            p,r,_,_=track.pose(tt)
            events.append(dict(time_s=tt,position_m=p.tolist(),orientation_deg=r))
        actor.update(position_m=events[0]["position_m"],orientation_deg=events[0]["orientation_deg"],
                     trajectory=events)
        site=item["witness"]
        u=cfg["users"][0]
        direction=np.asarray(site["rx_m"])-site["tx_m"]
        along=np.array([-direction[1],direction[0],0.])
        along/=np.linalg.norm(along)
        offset=along*item["rx_jitter_m"]
        u.update(position_m=(np.asarray(site["rx_m"])+offset).tolist(),trajectory=[])
        bs=cfg["base_stations"][0]
        bs["trajectory"]=[]
        panel=bs["panels"][0]
        if self.scale=="reduced":
            bs.update(position_m=site["tx_m"],orientation_deg=[0,0,0])
            panel.update(position_m=[0.,0.,0.],orientation_deg=[0.,0.,0.])
            panel["mechanics"].update(workspace_min_m=[-.12]*3,workspace_max_m=[.12]*3)
            cfg["users"][1].update(position_m=(np.asarray(site["rx_m"])+.75*along+offset).tolist(),trajectory=[])
        panel["orientation_deg"][0]+=item["anchor_orientation_deg"]
        panel["position_m"][0]+=item.get("anchor_translation_m",0.)
        cfg["rt"]["max_display_paths"]=0
        cfg=validate(cfg)
        world=TownWorld(cfg,self.vehicle)
        world.advance_to(max(0.,(item["tick"]-40)//10/10))
        anchor=world.snapshot()
        dx=item["amplitude_m"]
        angle=np.deg2rad(item.get("yaw_step_deg",.05 if item["cohort"]=="local_actions" else .3))
        def target(d,q,slot=panel):
            return constrained_target(cfg,bs["id"],slot["id"],[d,0,0],[0,0,q])
        actions=[[],[target(dx,0)],[target(-dx,0)],[target(0,angle)],[target(0,-angle)],[target(dx,angle)]]
        if len(bs["panels"])>1:
            actions[-1].append(target(-dx,-angle,bs["panels"][1]))
        result={}
        for name,commands in zip(item["pair_members"],actions,strict=True):
            world.restore(anchor)
            started=time.perf_counter()
            if commands:
                world.submit_many(commands)
            final=world.advance_to(t)
            if commands and not all(p["completed"] for p in final["mechanics"]):
                raise ValueError("Candidate target did not settle by the shared observation timestamp")
            result[name]=(final,commands,time.perf_counter()-started)
        reference=result["control"][0]
        for state,_,_ in result.values():
            np.testing.assert_array_equal(state["rx_port_positions"],reference["rx_port_positions"])
            np.testing.assert_array_equal(state["actors"][0]["vertices"],reference["actors"][0]["vertices"])
            assert state["timestamp"]==reference["timestamp"]
        return cfg,result


def select(plan,args):
    if plan.get("schema")!="wiwo-nwt-corpus-1":
        raise ValueError("Corpus plan schema mismatch")
    groups=[g for g in plan["groups"] if g["split"]==args.split]
    if not (0<=args.start<len(groups) and args.count>0 and args.start+args.count<=len(groups)):
        raise ValueError("Requested group interval exceeds named split")
    return groups[args.start:args.start+args.count]


def shard(args):
    plan=load_json(args.plan)
    selected=select(plan,args)
    if args.preflight:
        scenes=Scenes(args.assets,plan["scale"])
        for item in selected:
            cfg,states=scenes.group(item)
            print(item["id"],item["cohort"],states["control"][0]["timestamp"],
                  len(states),len(states["control"][0]["tx_port_positions"]),
                  cfg["radio"]["carrier_hz"],flush=True)
        return
    if not (args.out and args.smoke and args.arrays and args.max_seconds and args.disk_mib and args.allocator_mib):
        raise ValueError("Require calibration and array receipts, an output directory and agreed resource caps")
    diagnostic=load_json(args.arrays/"run.json")
    if diagnostic.get("status")!="completed" or plan["scale"] not in diagnostic.get("results",{}):
        raise ValueError("Require a completed measured array diagnostic at this scale")
    smoke,_,_=admitted_run(args.smoke,"smoke",2)
    assert diagnostic["prior_smoke_sha256"]==digest(args.smoke/"run.json")
    if not args.out.resolve().is_relative_to(ROOT/"artifacts/neural_sim_v3"):
        raise ValueError("Store private results inside the project")
    if min(args.max_seconds,args.disk_mib,args.allocator_mib)<1:
        raise ValueError("Resource limits must be positive")
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    runtime=audit_host()
    write_json(args.out/"runtime.json",runtime)
    budget_bytes=args.disk_mib*1024**2
    engine=None

    def budget():
        if time.perf_counter()-start>=args.max_seconds:
            raise TimeoutError("Approved wall cap")
        if sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())>budget_bytes:
            raise RuntimeError("Approved disk cap")
        if shutil.disk_usage(args.out).free<min(budget_bytes,256*1024**2):
            raise RuntimeError("Filesystem reserve reached")
        if engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>args.allocator_mib*1024**2:
            raise RuntimeError("Approved Dr.Jit allocator watermark")

    record=dict(status="running",plan_sha256=digest(args.plan),split=args.split,scale=plan["scale"],
                groups=[],requested=[x["id"] for x in selected],selected_device=runtime["cuda_visible_devices"],
                caps=dict(wall_s=args.max_seconds,disk_mib=args.disk_mib,drjit_mib=args.allocator_mib),
                smoke_source_hashes=smoke["sources"],array_diagnostic_sha256=digest(args.arrays/"run.json"))
    write_json(args.out/"run.json",record)
    try:
        record["variant"]=initialize_cuda(runtime)
        scenes=Scenes(args.assets,plan["scale"])
        p=part_materials(load_json(args.assets/"vehicle-receipt.json"),
                         scenes.base["radio"]["carrier_hz"],"nominal")
        write_json(args.out/"nominal-materials.json",p)
        with h5py.File(args.out/"native.h5","x") as f:
            f.attrs.update(source="Original Sionna RT 2.2.0 CUDA",split=args.split,
                           complete=False,plan_sha256=record["plan_sha256"])
            for item in selected:
                budget()
                cfg,states=scenes.group(item)
                initial=deepcopy(cfg)
                initial["actors"]=[]
                if engine is None:
                    engine=NativeRT(initial,check_budget=budget)
                    install_actor(engine,scenes.vehicle,p)
                engine.config=initial
                fingerprint_native=fingerprint(initial)
                h_group=f.create_group(item["id"])
                h_group.attrs["environment"]=json.dumps(item)
                h_group.attrs["config"]=json.dumps(cfg)
                h_group.attrs["complete"]=False
                for tag,(state,commands,mechanics_s) in states.items():
                    node=h_group.create_group(tag)
                    physical=expand_parts(state,scenes.vehicle,engine.actors)
                    physical["configuration_sha256"]=fingerprint_native
                    arrays=[]
                    want_paths=tag=="control" or item["capture_policy"]=="all"
                    engine.complete_path_sink=(lambda _,data: arrays.append(data)) if want_paths else None
                    result=engine.solve(physical)
                    h=result["H"]
                    node.create_dataset("H",data=h,compression="lzf")
                    node.create_dataset("frequency_offsets_hz",data=result["frequency_offsets_hz"])
                    node.create_dataset("rx_valid",data=result["rx_valid"])
                    node.create_dataset("physical_json",data=json.dumps(plain(state)),dtype=h5py.string_dtype())
                    node.attrs["commands"]=json.dumps(commands)
                    node.attrs["timing"]=json.dumps(plain(dict(
                        mechanics_s=mechanics_s,solver_s=result["solver_wall_seconds"],update_s=result["geometry_update_seconds"],
                        batches=result["batches"],memory_bytes=result["allocator_peak_bytes"],scene_hash=result["scene_hash"])))
                    if want_paths:
                        np.testing.assert_allclose(reconstruct_cfr(arrays,initial),h,atol=2e-10,rtol=3e-5)
                        paths=node.create_group("path_tables")
                        for i,table in enumerate(arrays):
                            dst=paths.create_group(str(i))
                            for key,value in table.items():
                                if value.dtype.kind in ("S","U"):
                                    dst.attrs[key]=str(value)
                                else:
                                    dst.create_dataset(key,data=value,compression="lzf" if value.ndim else None)
                    f.flush()
                    budget()
                h_group.attrs["complete"]=True
                f.flush()
                record["groups"].append(item["id"])
                write_json(args.out/"run.json",record)
            f.attrs["complete"]=True
        record["status"]="completed"
    except BaseException as error:
        record.update(status="failed_or_interrupted",error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if engine is not None:
            engine.close()
        record["elapsed_s"]=time.perf_counter()-start
        write_json(args.out/"run.json",record)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("plan")
    p.add_argument("--routes",type=Path,required=True)
    p.add_argument("--groups",type=int,required=True)
    p.add_argument("--scale",choices=("reduced","full64"),required=True)
    p.add_argument("--seed",type=int,default=13723)
    p.add_argument("--out",type=Path,required=True)
    s=sub.add_parser("shard")
    s.add_argument("--plan",type=Path,required=True)
    s.add_argument("--split",choices=SPLITS,required=True)
    s.add_argument("--assets",type=Path,default=ROOT/"artifacts/neural_sim_v3/town-assets")
    s.add_argument("--start",type=int,default=0)
    s.add_argument("--count",type=int,required=True)
    s.add_argument("--preflight",action="store_true")
    for path in ("out","smoke","arrays"):
        s.add_argument("--"+path,type=Path)
    for number in ("max-seconds","disk-mib","allocator-mib"):
        s.add_argument("--"+number,type=int)
    args=cli.parse_args()
    (freeze if args.mode=="plan" else shard)(args)
