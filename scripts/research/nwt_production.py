"""Verified 504-state production scheduler, resumable native execution and fold merge."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import stat
from statistics import mean
import subprocess
import sys
import time

from nwt_corpus import Scenes
from nwt_group_store import fsync_dir, merge_fold, sha_file, verify_published, write_group
from nwt_native_results import admitted_run, load_json
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.neural_sim_v3.vehicle import install_actor, part_materials
from wiwo_ma.platform.config import ROOT
from wiwo_ma.platform.native_rt import NativeRT

BASE=ROOT/"artifacts/neural_sim_v3"
P=BASE/"production-01"
RUN_ROOT=P/"corpus-504"
SCHEMA="nwt-production-execution-1"


def published(root,task):
    return root/"groups"/task["scale"]/task["item"]["split"]/task["item"]["id"]


def current_bytes(root):
    total=0
    for f in root.rglob("*"):
        try:
            info=f.stat()
        except FileNotFoundError:
            # A different lane may publish a staged directory concurrently.
            continue
        if stat.S_ISREG(info.st_mode):
            total+=info.st_size
    return total


def read_schedule():
    path=P/"execution-schedule.json"
    schedule=load_json(path)
    assert schedule["schema"]==SCHEMA
    for rel,val in schedule["bound_inputs"].items():
        if sha_file(ROOT/rel)!=val:
            raise ValueError(f"Frozen execution input changed: {rel}")
    return schedule


def measured_profile(cost):
    original=load_json(P/"cost-gpu-0"/"run.json")
    output={}
    for name,poses in cost["cases"].items():
        a=[x["warm_CSI_only"] for x in poses.values()]
        b=[x["complete_export"] for x in poses.values()]
        profile=original["cases"][name]
        first=next(iter(poses.values()))
        maximum_only=max(x["solve_wall_s"]+x["CSI_write_s"] for x in a)
        # Export timing may benefit from the immediately preceding warm solve.
        # Use the positive paired max or the observed extra capture/export work.
        extra=max(max(x["solve_wall_s"]-y["solve_wall_s"],
                      x["CFR_and_capture_s"]-y["CFR_and_capture_s"])
                  for x,y in zip(b,a,strict=True))
        output[name]=dict(only_s=mean(x["solve_wall_s"]+x["CSI_write_s"] for x in a),
             only_envelope_s=maximum_only,
             export_s=mean(x["solve_wall_s"]+x["CSI_write_s"] for x in b),
             export_envelope_s=max(maximum_only+extra,max(x["solve_wall_s"]+x["CSI_write_s"] for x in b)),
             mechanics_mean_s=mean(x["mechanics_s"] for x in poses.values()),
             mechanics_envelope_s=max(x["mechanics_s"] for x in poses.values()),
             start_s=profile["scene_initialization_s"]+profile["actor_install_s"]+
                        max(0,first["cold_trace"]["solve_wall_s"]-first["warm_CSI_only"]["solve_wall_s"]),
             raw_csi_bytes=b[0]["CSI_raw_bytes"],npz_csi_bytes=mean(x["CSI_compressed_bytes"] for x in b),
             raw_paths_bytes=mean(x["path_raw_bytes"] for x in b),
             npz_paths_bytes=mean(x["path_npz_bytes"] for x in b),
             state_meta_bytes=mean((P/"cost-gpu-0"/name/p/"physical-state.json").stat().st_size
                                  for p in poses),
             drjit_peak_bytes=max(x["allocator_watermark_bytes"] for x in b))
    return output


def build_schedule():
    audit_path=P/"full64-verified.json"
    audit=load_json(audit_path)
    assert audit["verified_saved_CSI"]==17 and sha_file(P/"cost-gpu-0"/"run.json")==audit["cost_receipt_sha256"]
    profile=measured_profile(audit)
    inputs=[audit_path,P/"cost-gpu-0/run.json",BASE/"smoke-gpu/run.json",BASE/"town-assets/vehicle-receipt.json",
            BASE/"town-assets/dynamic-config.json"]
    tasks=[]
    for name in ("reduced-72.json","full64-12.json"):
        path=P/name
        inputs.append(path)
        version=sha_file(path)
        plan=load_json(path)
        scale=plan["scale"]
        assert plan["mechanical_preflight"]=="all_frozen_candidates_replayed"
        seen={}
        for item in plan["groups"]:
            r=item["route"]
            assert r not in seen or seen[r]==item["split"]
            seen[r]=item["split"]
            cap=6 if item["capture_policy"]=="all" else 1
            w=profile[scale]
            typical=(6-cap)*w["only_s"]+cap*w["export_s"]+6*w["mechanics_mean_s"]
            high=(6-cap)*w["only_envelope_s"]+cap*w["export_envelope_s"]+6*w["mechanics_envelope_s"]
            tasks.append(dict(scale=scale,item=item,plan_sha256=version,path_states=cap,
                              predicted_s=typical,envelope_s=high))
    assert len(tasks)==84 and sum(t["path_states"] for t in tasks)==269
    assert Counter(t["scale"] for t in tasks)=={"reduced":72,"full64":12}
    out=dict(schema=SCHEMA,profile=profile,tasks=tasks,
             bound_inputs={str(p.relative_to(ROOT)):sha_file(p) for p in inputs},
             physical_scope="2.8 GHz, LOS, specular depth 3, 100000 rays/source; not converged by the 200000-ray probe",
             repeat_floor=audit["array_warm_repeat_nmse_max"])
    with (P/"execution-schedule.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    return out


def assign(tasks,profile,gpus):
    bins={i:[] for i in gpus}
    totals={i:0. for i in gpus}
    scopes={i:set() for i in gpus}
    for task in sorted(tasks,key=lambda t:-t["envelope_s"]):
        sc=task["scale"]
        device=min(gpus,key=lambda i:(totals[i]+(profile[sc]["start_s"] if sc not in scopes[i] else 0),i))
        bins[device].append(task)
        totals[device]+=task["envelope_s"]
        if sc not in scopes[device]:
            scopes[device].add(sc)
            totals[device]+=profile[sc]["start_s"]
    return {device:sorted(work,key=lambda t:(t["scale"],t["item"]["split"]!="train",t["item"]["id"]))
            for device,work in bins.items()}


def estimated(tasks,prof):
    start=sum(prof[x]["start_s"] for x in {t["scale"] for t in tasks})
    raw=packed=0.
    for t in tasks:
        p=prof[t["scale"]]
        raw+=6*(p["raw_csi_bytes"]+p["state_meta_bytes"])+t["path_states"]*p["raw_paths_bytes"]
        packed+=6*(p["npz_csi_bytes"]+p["state_meta_bytes"])+t["path_states"]*p["npz_paths_bytes"]
    return dict(groups=len(tasks),states=len(tasks)*6,estimated_card_s=start+sum(t["predicted_s"] for t in tasks),
                timing_envelope_s=start+sum(t["envelope_s"] for t in tasks),raw_plus_pose_bytes=round(raw),
                proxy_compact_disk_bytes=round(packed),
                scope_counts=dict(Counter(t["scale"] for t in tasks)),
                fold_counts=dict(Counter(t["item"]["split"] for t in tasks)))


def budgets(schedule):
    prof=schedule["profile"]
    tasks=schedule["tasks"]
    table={}
    for n in (1,2,4):
        actual=assign(tasks,prof,list(range(n)))
        table[str(n)]={str(device):estimated(work,prof) for device,work in actual.items()}
    scenarios={}
    for n in (504,2000,10000,50000):
        populations={"full64":round(n/7)}
        populations["reduced"]=n-populations["full64"]
        variable=0.
        bound=0.
        path_count=0
        raw=packed=0.
        for s,count in populations.items():
            q=prof[s]
            full=round(count*(37/72 if s=="full64" else 232/432))
            path_count+=full
            variable+=(count-full)*q["only_s"]+full*q["export_s"]+count*q["mechanics_mean_s"]
            bound+=(count-full)*q["only_envelope_s"]+full*q["export_envelope_s"]+count*q["mechanics_envelope_s"]
            raw+=count*(q["raw_csi_bytes"]+q["state_meta_bytes"])+full*q["raw_paths_bytes"]
            packed+=count*(q["npz_csi_bytes"]+q["state_meta_bytes"])+full*q["npz_paths_bytes"]
        cold=sum(q["start_s"] for q in prof.values())
        scenarios[str(n)]=dict(physical_states=populations,path_outputs=path_count,
            expected_active_card_hours_on_one=(variable+cold)/3600,
            raw_plus_pose_GiB=raw/2**30,NPZ_equivalent_plus_pose_GiB=packed/2**30,
            projections={str(g):dict(active_card_hours=(variable+g*cold)/3600,
                          ideal_wall_hours=(variable/g+cold)/3600,
                          observed_pose_envelope_wall_hours=(bound/g+cold)/3600) for g in (1,2,4)})
    return dict(scope="2 measured cost poses per tier; no saturation, production HDF5 or long-trajectory setup data yet",
                assignment_504=table,projections=scenarios,profile=prof,
                notes="Fixed runtime and mechanism scope. NPZ bytes proxy, not measured production HDF5. Merged copy and failed attempts add disk.")


def native_worker(a, *, scene_factory=Scenes):
    from mitsuba import set_variant
    data=load_json(a.assignment)
    gpu=data["gpu"]
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(gpu):
        raise ValueError("Worker must inherit only the assigned GPU")
    set_variant("cuda_ad_mono_polarized")
    loaded=None
    scenes=None
    engine=None
    start=time.monotonic()
    root=Path(data["root"])
    attempt=a.assignment.parent
    def budget():
        if time.monotonic()-start>data["seconds"]:
            raise TimeoutError("Allocated worker wall time finished")
        if engine is not None and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>data["allocator_mib"]*2**20:
            raise RuntimeError("Approved Dr.Jit allocator watermark exceeded")
        if current_bytes(root)>data["disk_mib"]*2**20:
            raise RuntimeError("Corpus disk cap reached")
        if shutil.disk_usage(root).free<256*2**20:
            raise RuntimeError("Filesystem reserve reached")
    committed=[]
    try:
        for work in data["tasks"]:
            budget()
            to=published(root,work)
            to.parent.mkdir(parents=True,exist_ok=True)
            lock=to.with_name(to.name+".lock")
            with lock.open("a") as fh:
                fcntl.flock(fh,fcntl.LOCK_EX)
                if verify_published(to,work):
                    continue
                if loaded!=work["scale"]:
                    if engine is not None:
                        engine.close()
                        engine=None
                    loaded=work["scale"]
                    scenes=scene_factory(BASE/"town-assets",loaded)
                start_cpu=time.perf_counter()
                cfg,states=scenes.group(work["item"])
                cpu=time.perf_counter()-start_cpu
                if engine is None:
                    native=dict(cfg,actors=[])
                    engine=NativeRT(native,check_budget=budget)
                    recipe=part_materials(load_json(BASE/"town-assets/vehicle-receipt.json"),2.8e9,"nominal")
                    install_actor(engine,scenes.vehicle,recipe)
                    write_json(attempt/f"{loaded}-nominal-materials.json",recipe)
                stage=attempt/(loaded+"-"+work["item"]["id"]+".staged")
                stage.mkdir(exist_ok=False)
                proof=write_group(stage,work,cfg,states,engine,scenes.vehicle,gpu,budget)
                stage.rename(to)
                fsync_dir(to.parent)
                committed.append(dict(group=proof["group"],scale=loaded,bytes=proof["bytes"],mechanical_prepare_s=cpu))
                print(f"committed {loaded}/{proof['group']} {proof['states']} states on GPU {gpu}",flush=True)
        state=dict(status="completed",groups=committed)
    except BaseException as exc:
        state=dict(status="failed",error=f"{type(exc).__name__}: {exc}",groups=committed)
        raise
    finally:
        if engine is not None:
            engine.close()
        if "state" in locals():
            write_json(attempt/"worker-result.json",state)


def available_tasks(root,schedule,deep=False):
    result=[]
    found=[]
    for task in schedule["tasks"]:
        current=verify_published(published(root,task),task,deep=deep)
        if current:
            found.append(current)
        else:
            result.append(task)
    return result,found


def run(a,schedule,root,*,assignment=assign,worker_script=Path(__file__),smoke=None):
    if len(set(a.gpus))!=len(a.gpus) or any(x not in range(4) for x in a.gpus):
        raise ValueError("Use unique explicitly allocated L40 slots 0–3")
    if min(a.wall_seconds,a.disk_mib,a.allocator_mib,a.attempts)<1:
        raise ValueError("Explicit positive resource bounds are required")
    started=time.monotonic()
    root.mkdir(parents=True,exist_ok=True)
    with (root/".scheduler.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        admission={}
        if smoke is None:
            admitted_run(BASE/"smoke-gpu","smoke",2)
        else:
            from nwt_acquisition_admission import bind_acquisition
            admission["native_admission_sha256"]=bind_acquisition(
                root,schedule["plan_sha256"],smoke,worker_script
            )
        pending,_=available_tasks(root,schedule)
        for trial in range(a.attempts):
            if not pending:
                break
            cap=a.wall_seconds-(time.monotonic()-started)
            if cap<=0:
                break
            batch=root/"attempts"/f"{time.time_ns()}-round-{trial+1}"
            batch.mkdir(parents=True,exist_ok=False)
            assigned=assignment(pending,schedule["profile"],a.gpus)
            running=[]
            try:
                for g,tasks in assigned.items():
                    if not tasks:
                        continue
                    lane=batch/f"gpu-{g}"
                    lane.mkdir()
                    execution=lane/"assignment.json"
                    write_json(execution,dict(gpu=g,root=str(root),tasks=tasks,seconds=cap,
                                               runner_sha256=sha_file(worker_script),
                                               writer_sha256=sha_file(Path(__file__).with_name("nwt_group_store.py")),
                                               disk_mib=a.disk_mib,allocator_mib=a.allocator_mib,**admission))
                    log=(lane/"worker.log").open("x")
                    environment=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
                    proc=subprocess.Popen([sys.executable,str(worker_script.resolve()),"worker","--assignment",str(execution)],
                                          env=environment,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
                    running.append((proc,log,g))
                    print(f"GPU {g}: {len(tasks)} groups, log {lane/'worker.log'}",flush=True)
                while any(p.poll() is None for p,_,_ in running):
                    if time.monotonic()-started>=a.wall_seconds:
                        break
                    time.sleep(.25)
            finally:
                for proc,_,_ in running:
                    if proc.poll() is None:
                        proc.terminate()
                stop_at=time.monotonic()+5
                for proc,log,_ in running:
                    try:
                        proc.wait(timeout=max(0,stop_at-time.monotonic()))
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    log.close()
                write_json(batch/"result.json",dict(returncodes={str(g):p.returncode for p,_,g in running}))
            pending,done=available_tasks(root,schedule)
            print(f"Committed groups {len(done)}/{len(schedule['tasks'])}",flush=True)
        pending,done=available_tasks(root,schedule)
        write_json(root/"run.json",dict(status="complete" if not pending else "partial",
            completed_groups=len(done),completed_states=sum(x["states"] for x in done),
            pending_groups=[dict(scale=t["scale"],group=t["item"]["id"]) for t in pending],
            wall_seconds=time.monotonic()-started,gpus=a.gpus,**admission))
        return 0 if not pending else 2


def merge(all_tasks,root):
    left,done=available_tasks(root,dict(tasks=all_tasks))
    if left or len(done)!=84:
        raise ValueError("All 84 groups must be committed before split release")
    combinations=defaultdict(list)
    for task in all_tasks:
        combinations[(task["scale"],task["item"]["split"])].append(task)
    receipts={}
    for (scale,split),tasks in combinations.items():
        target=root/"merged"/scale/split
        receipts[f"{scale}/{split}"]=merge_fold(root,target,tasks)
    manifest=dict(n_groups=len(done),states=sum(x["states"] for x in done),
         path_labeled_states=sum(x["path_labeled_states"] for x in done),folds=receipts)
    assert manifest["states"]==504 and manifest["path_labeled_states"]==269
    write_json(root/"merged"/"manifest.json",manifest)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cmds=cli.add_subparsers(dest="command",required=True)
    cmds.add_parser("prepare")
    for name in ("verify","merge","run"):
        p=cmds.add_parser(name)
        p.add_argument("--root",type=Path,default=RUN_ROOT)
        if name=="run":
            p.add_argument("--gpus",type=int,nargs="+",required=True)
            for key in ("--wall-seconds","--disk-mib","--allocator-mib"):
                p.add_argument(key,type=int,required=True)
            p.add_argument("--attempts",type=int,default=2)
    w=cmds.add_parser("worker")
    w.add_argument("--assignment",type=Path,required=True)
    a=cli.parse_args()
    if a.command=="worker":
        def stop(*_):
            raise InterruptedError("Native scheduler wall cap or manual stop")
        signal.signal(signal.SIGTERM,stop)
        native_worker(a)
        return 0
    if a.command=="prepare":
        schedule=read_schedule() if (P/"execution-schedule.json").exists() else build_schedule()
        out=budgets(schedule)
        write_json(P/"measured-production-budget.json",out)
        print(json.dumps(out,indent=2))
        return 0
    schedule=read_schedule()
    root=a.root.resolve()
    if root==P or not root.is_relative_to(P):
        cli.error("Use a separate private corpus directory under production-01")
    if a.command=="run":
        return run(a,schedule,root)
    if a.command=="merge":
        merge(schedule["tasks"],root)
        return 0
    left,done=available_tasks(root,schedule,deep=True)
    print(json.dumps(dict(committed_groups=len(done),states=sum(x["states"] for x in done),
                         path_states=sum(x["path_labeled_states"] for x in done),missing=len(left)),indent=2))
    return 0 if not left else 2


if __name__=="__main__":
    raise SystemExit(main())
