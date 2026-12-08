"""Resumable four-lane native Full64 trajectory acquisition."""

import argparse
import fcntl
import os
from pathlib import Path
import time

import numpy as np

from dcn2_capture import physical_hash, smoke_admission
from dcn4_city import digest, read, write_json
from nwt_cost_probe import solve
from pnwo_cir_capture import compact
from pnwo_dynamic_corpus import ASSETS
from ssnaes_domain import OUT, world_for
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT


def verified(path, row, expected, plan):
    assert row["physical_sha256"]==expected and row["plan_sha256"]==plan
    assert row["H_shape"]==[40,1,64,64]
    assert digest(path/"channel.npz")==row["CSI_sha256"]
    assert fingerprint(read(path/"native-config.json"))==row["config_sha256"]
    for name, q in row["paths"].items():
        assert digest(path/name)==q["sha256"]


def run(out, lane):
    domain_path = out/"scenario-domain.json"
    domain = read(domain_path)
    guard = smoke_admission()
    runtime = audit_host()
    assert runtime["runtime_versions"]==guard["versions"]
    cuda = initialize_cuda(runtime)
    materials = part_materials(read(ASSETS/"vehicle-receipt.json"), domain["radio"]["carrier_hz"], "nominal")
    folder = out/"native"/f"lane-{lane}"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        acquire(domain,out,folder,lane,cuda,materials,guard)


def acquire(domain,out,folder,lane,cuda,materials,guard):
    mark = time.perf_counter()
    engine = None
    validator = None
    records = {}
    target = folder/"run.json"
    if target.exists():
        rr = read(target)
        assert rr["domain_sha256"]==digest(out/"scenario-domain.json")
        if rr["status"]=="completed":
            return
    complete = False

    def limit():
        if time.perf_counter()-mark>5200:
            raise TimeoutError("Trajectory lane elapsed budget")
        if engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30:
            raise MemoryError("Native trajectory lane reached 24 GiB allocator watermark")

    shard_path = out/"capture-shards.json"
    shards = read(shard_path)
    assert shards["domain_sha256"]==digest(out/"scenario-domain.json")
    assignments = {x["episode"]: x for x in shards["lanes"][str(lane)]}
    try:
        for spec in domain["episodes"]:
            if spec["id"] not in assignments:
                continue
            assigned = assignments[spec["id"]]
            plan = out/"plans"/f"{spec['id']}.json"
            assert digest(plan)==spec["plan_sha256"]
            blob = read(plan)
            cfg = blob["config"]
            path = folder/spec["id"]
            path.mkdir(exist_ok=True)
            results = {}
            for is_branch, rows in ((False,blob["frames"][assigned["start"]:assigned["stop"]]),
                                    (True,blob["branches"] if assigned["branches"] else [])):
                for j,r in enumerate(rows):
                    limit()
                    if not is_branch:
                        j = r["step"]
                    label = f"branch-{j:02d}" if is_branch else f"step-{j:03d}"
                    dest = path/label
                    state = r["physical"]
                    assert physical_hash(state)==r["state_sha256"]
                    if dest.exists():
                        q = read(dest/"receipt.json")
                        verified(dest,q,r["state_sha256"],spec["plan_sha256"])
                    else:
                        native, compact_state, selected = compact(cfg,state,4)
                        assert len(selected)==64
                        if engine is None:
                            scene, _, _ = world_for(spec)
                            validator = scene.vehicle
                            engine = NativeRT(native,check_budget=limit)
                            install_actor(engine,validator,materials)
                        assert engine.config["scene"]==native["scene"]
                        engine.config = native
                        for actor in compact_state["actors"]:
                            actor["rotation_matrix"] = np.asarray(actor["rotation_matrix"], np.float64)
                            actor["position_m"] = np.asarray(actor["position_m"], np.float64)
                        expanded = expand_parts(compact_state,validator,engine.actors)
                        interim = path/f".{label}-{time.time_ns()}"
                        export = is_branch or j in (0,spec["count"]-1) or j%8==0
                        q,h = solve(engine,expanded,native,interim,export,limit)
                        assert h.shape==(40,1,64,64) and np.isfinite(h).all()
                        q.update(physical_sha256=r["state_sha256"], plan_sha256=spec["plan_sha256"],
                                 config_sha256=fingerprint(native), csi_source="Sionna RT 2.2.0 full per-port",
                                 controller_snapshot_in_plan=True, complete_CIR=export,
                                 radio_budget=native["rt"]["samples_per_src"])
                        write_json(interim/"receipt.json",q)
                        interim.rename(dest)
                    results[label]=q
                    if is_branch or j%5==0:
                        print(spec["id"],label,round(q["solve_wall_s"],3),flush=True)
            records[spec["id"]]=results
        complete = True
    finally:
        if engine:
            engine.close()
        write_json(target,dict(status="completed" if complete else "interrupted",
                   domain_sha256=digest(out/"scenario-domain.json"), native_rt_sha256=guard["native_rt_sha256"],
                   shards_sha256=digest(shard_path),
                   variant=cuda,gpu=os.environ["CUDA_VISIBLE_DEVICES"], wall_s=time.perf_counter()-mark,
                   lane=lane,episodes=records))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lane",type=int,choices=range(4),required=True)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    run(a.out,a.lane)
