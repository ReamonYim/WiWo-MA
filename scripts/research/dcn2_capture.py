"""Frozen, resumable on/off Actor pairs and exact Full64 counterfactual arms."""

import argparse
from copy import deepcopy
import fcntl
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn_capture import physical_hash, read, verify
from nwt_cost_probe import solve
from nwt_native_results import admitted_run
from pnwo_cir_capture import STUDY, compact
from pnwo_cir_mechanics import SharedWorld
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, DynamicScenes
from wiwo_ma.neural_sim_v3.native import audit_host, digest, initialize_cuda, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import ROOT, fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target

OUT = ROOT / "artifacts/neural_wireless_environment_v2"
ARMS = ("control", "micro", "rotation", "joint")
ATLAS = "dcn2-pairs-v1"
SITES = (
    ("train", 0, "pre_entry"), ("train", 1, "pre_entry"),
    ("train", 2, "pre_entry"), ("train", 0, "deep_block"),
    ("train", 1, "deep_block"), ("train", 2, "deep_block"),
    ("train", 0, "specular_birth"), ("train", 1, "specular_birth"),
    ("train", 0, "pre_exit"), ("train", 1, "pre_exit"),
    ("pose", 0, "recovered"), ("pose", 1, "recovered"),
    ("region", 0, "deep_block"), ("region", 1, "pre_exit"),
    ("route", 3, "pre_entry"), ("route", 3, "recovered"),
)


def make_states(scenes, site):
    item = site["item"]
    config = scenes.configuration(item)
    for u in config["users"]:
        u["position_m"] = (np.asarray(u["position_m"]) + [*site["shift_m"], 0]).tolist()
    config = validate(config)
    world = SharedWorld(config, scenes.vehicle)
    target = item["tick"] / 100
    world.advance_to((item["tick"] - 75) / 100)
    snapshot = world.snapshot()
    bs = config["base_stations"][0]
    wave = 299792458. / config["radio"]["carrier_hz"]
    chosen = ((1, 6, 10, 15), (2, 5, 11, 14))[site["number"] % 2]
    results = {}
    for a in ARMS:
        world.restore(snapshot)
        actions = []
        for j, panel in enumerate(bs["panels"]):
            dx = site["base_mm"] * .001 * (-1)**j
            yaw = site["base_yaw"] * (-1)**j
            if j in chosen:
                if a == "micro":
                    dx += site["sense"] * wave / 32 * (-1)**j
                elif a == "rotation":
                    yaw += site["sense"] * .65 * (-1)**j
                elif a == "joint":
                    dx -= site["sense"] * wave / 8 * (-1)**j
                    yaw -= site["sense"] * .85 * (-1)**j
            if dx or yaw:
                actions.append(constrained_target(config, bs["id"], panel["id"], [dx,0,0],
                                                  [0,0,np.deg2rad(yaw)]))
        if actions:
            world.submit_many(actions)
        state = world.advance_to(target)
        assert all(x["completed"] for x in state["mechanics"])
        assert (len(state["tx_port_positions"]),len(state["rx_port_positions"])) == (64,40)
        if a != "control":
            base = results["control"][0]
            for k in ("rx_port_positions", "rx_port_orientations_rad"):
                np.testing.assert_array_equal(base[k],state[k])
            assert physical_hash(base["actors"]) == physical_hash(state["actors"])
        results[a] = state, actions
    return config, results


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    plan = out/"plan.json"
    if plan.exists():
        raise FileExistsError(plan)
    src = STUDY/"plan.json"
    candidates = {x["id"]:x for x in read(src)["groups"] if x["split"] != "blind"}
    scene = DynamicScenes(ASSETS,"full64")
    groups = []
    for i,(split,line,event) in enumerate(SITES):
        item = candidates[f"v3-{line:02d}-{event}"]
        millimetres = (i % 5 - 2) * 4. + .7
        shift = (millimetres*.001, (.3+2*(i%3-1))*.001)
        if split == "region":
            shift = (-.052,.037) if line==0 else (.068,-.041)
        group = dict(group=f"pair-{i:02d}", number=i, fold=split, site=f"v3-{line:02d}",
                     item=item, shift_m=list(shift), base_mm=(i%7-3)*.84+.17,
                     base_yaw=(i%5-2)*.09+.031,sense=(-1)**i,lane=i%4)
        config, states = make_states(scene,group)
        group["config_sha256"] = fingerprint(config)
        group["states"] = {name:{str(actor):physical_hash(state if actor else dict(state,actors=[]))
                                 for actor in (0,1)} for name,(state,_) in states.items()}
        groups.append(group)
        print("frozen",group["group"],split,item["id"],flush=True)
    write_json(plan,dict(schema=ATLAS,source_sha256=digest(src),source_path=str(src),
                         groups=groups,arms=list(ARMS),states=128,protocol=scene.base["rt"],
                         radio=scene.base["radio"],blind_access=False))


def smoke_admission():
    smoke = read(DEFAULT_ROOT/"smoke-current.json")
    location=Path(smoke["directory"])
    for filename,key in (("run.json","run_sha256"),("runtime.json","runtime_sha256"),
                         ("completed-states.json","commit_sha256")):
        assert digest(location/filename)==smoke[key]
    admitted_run(location,"smoke",2)
    return smoke


def capture(out,lane):
    plan_path=out/"plan.json"
    plan=read(plan_path)
    assert plan["schema"]==ATLAS and plan["source_sha256"]==digest(Path(plan["source_path"]))
    smoke=smoke_admission()
    runtime=audit_host()
    assert runtime["runtime_versions"]==smoke["versions"]
    variant=initialize_cuda(runtime)
    started=perf_counter()
    scene=DynamicScenes(ASSETS,"full64")
    materials=part_materials(read(ASSETS/"vehicle-receipt.json"),plan["radio"]["carrier_hz"],"nominal")
    root=out/"native"/f"lane-{lane}"
    root.mkdir(parents=True,exist_ok=True)
    source=digest(plan_path)
    engine=None

    def check():
        if perf_counter()-started>1500:
            raise TimeoutError("Native paired lane budget")
        if engine is not None and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA) > 24*2**30:
            raise RuntimeError("Paired lane reached 24 GiB allocator watermark")

    with (root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run=dict(lane=lane,physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],plan_sha256=source,
                 variant=variant,smoke_run_sha256=smoke["run_sha256"],status="running",rows={})
        try:
            prepared=[]
            for group in plan["groups"]:
                if group["lane"]!=lane:
                    continue
                config,states=make_states(scene,group)
                assert fingerprint(config)==group["config_sha256"]
                prepared.append((group,config,states))
            for actor in (0,1):
                for group, config, states in prepared:
                    for arm,(physical,actions) in states.items():
                        check()
                        state=physical if actor else dict(physical,actors=[])
                        key=f"{group['group']}-{arm}-{actor}"
                        expected=group["states"][arm][str(actor)]
                        assert physical_hash(state)==expected
                        target=root/key
                        if target.exists():
                            row=read(target/"receipt.json")
                            verify(target,row,expected,source)
                            run["rows"][key]=row
                            continue
                        native,s,indices=compact(config,state,4)
                        assert len(indices)==64
                        if engine is None:
                            t=perf_counter()
                            engine=NativeRT(native,check_budget=check)
                            run["scene_init_s"]=perf_counter()-t
                        engine.config=native
                        if actor:
                            if not engine.actors:
                                t=perf_counter()
                                install_actor(engine,scene.vehicle,materials)
                                run["actor_mesh_init_s"]=perf_counter()-t
                            s=expand_parts(s,scene.vehicle,engine.actors)
                        temp=root/f".{key}-{os.getpid()}"
                        row,h=solve(engine,s,native,temp,True,check)
                        assert h.shape==(40,1,64,64) and np.isfinite(h).all() and np.any(h)
                        write_json(temp/"physical-state.json",state)
                        row.update(arm=arm,actor=bool(actor),group=group["group"],fold=group["fold"],
                                   configuration_sha256=fingerprint(native),physical_sha256=expected,
                                   plan_sha256=source,actions=actions,
                                   source_rt=smoke["native_rt_sha256"],materials_sha256=digest(out/"materials.json"))
                        write_json(temp/"receipt.json",row)
                        temp.rename(target)
                        run["rows"][key]=row
                        write_json(root/"run.json",run)
                        print(key,row["solve_wall_s"],flush=True)
            run["status"]="completed"
        except BaseException as exc:
            run.update(status="failed",error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if engine:
                engine.close()
            run["wall_s"]=perf_counter()-started
            write_json(root/"run.json",run)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","capture"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--lane",type=int,choices=range(4),default=0)
    a=p.parse_args()
    if a.command=="freeze":
        freeze(a.out)
        plan=read(a.out/"plan.json")
        write_json(a.out/"materials.json",part_materials(read(ASSETS/"vehicle-receipt.json"),
                   plan["radio"]["carrier_hz"],"nominal"))
    else:
        capture(a.out,a.lane)


if __name__=="__main__":
    main()
