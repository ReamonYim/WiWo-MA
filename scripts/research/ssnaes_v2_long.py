"""Freeze a full V2 radio rollout before adding same-trajectory native checkpoints."""

from argparse import ArgumentParser
import fcntl
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np

from dcn2_capture import physical_hash, smoke_admission
from dcn2_mechanics import packet_rows
from dcn4_city import digest, read, write_json
from dcn_env import communication
from nwt_cost_probe import solve
from pnwo_anchor_kernels import deployed
from pnwo_cir_capture import compact
from pnwo_dynamic_corpus import ASSETS
from ssnaes_capture import verified
from ssnaes_domain import STEP, targets, world_for
from ssnaes_v2_common import OLD, OUT
from ssnaes_v2_runtime import ResidentV2
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import fingerprint
from wiwo_ma.platform.native_rt import NativeRT


NEW=(40,75,150,250,300,375,403,406,409,412,418,421,424,435,440,550,600,950)


def long_spec():
    setup=read(OLD/"plans/episode-15.json")["spec"]
    return dict(setup,phase=3.484,id="long-heldout",start_tick=77,motion_scale=.55)


def trajectory():
    old=read(OLD/"long-holdout/plan.json")
    spec=long_spec()
    start=spec["start_tick"]
    scene,cfg,world=world_for(spec)
    world.advance_to(start*STEP)
    samples={}
    packets=[]
    desired=set(old["samples"])|set(NEW)
    for i in range(1081):
        tick=start+i
        if i:
            pose=world.apply(targets(cfg,spec,tick-1) if (tick-1)%10==0 else [],tick*STEP)
        else:
            pose=world.state()
        if i in desired:
            samples[i]=pose
            if str(i) in old["state_sha256"]:
                assert physical_hash(pose)==old["state_sha256"][str(i)]
        packets.append(packet_rows([pose])[0])
    return scene,cfg,samples,np.stack(packets)


def save_states(root,states,expected):
    directory=root/"physical"
    directory.mkdir(exist_ok=True)
    for step,value in states.items():
        assert expected[str(step)]==physical_hash(value)
        dest=directory/f"step-{step:04d}.json"
        if dest.exists():
            assert physical_hash(read(dest))==expected[str(step)]
        else:
            write_json(dest,value)


def forecast(out):
    root=out/"long"
    root.mkdir(exist_ok=True)
    done=root/"prediction-commit.json"
    if done.exists():
        assert digest(root/"predictions.npz")==read(done)["predictions_sha256"]
        return
    _,_,states,packets=trajectory()
    before=perf_counter()
    saved=[]
    full=[]
    with ResidentV2(out) as model:
        model.reset()
        for i,row in enumerate(packets):
            if i in states:
                h=model.query(row[None],full=True)[0]
                saved.append(h)
                full.append(i)
            else:
                model.query(row[None])
        with np.load(OLD/"paths/reconvergent.npz",allow_pickle=False) as z:
            two=z["packets"]
        results=[]
        model.reset()
        model.clone_state()
        for path in two:
            model.restore_state()
            for row in path[:-1]:
                model.query(row[None])
            results.append(model.query(path[-1:],full=True))
        np.testing.assert_array_equal(results[0],results[1])
    payload=root/"predictions.npz"
    tmp=payload.with_name(".predictions.npz")
    np.savez_compressed(tmp,H=np.stack(saved),ticks=np.asarray(full))
    tmp.replace(payload)
    plan=dict(steps=1080,step_s=STEP,controls="Physical replay of the V1 frozen long-trace script.",
        state_hashes={str(k):physical_hash(v) for k,v in states.items()},old_reference_samples=read(
            OLD/"long-holdout/plan.json")["samples"],fresh_native_samples=NEW)
    save_states(root,states,plan["state_hashes"])
    write_json(root/"plan.json",plan)
    write_json(done,dict(predictions_sha256=digest(payload),plan_sha256=digest(root/"plan.json"),
        weights_sha256=digest(out/"fit/frozen.json"),runtime_s=perf_counter()-before,full_radio_steps=1081,
        terminal_same_state_max_abs=float(abs(results[0]-results[1]).max()),online_RT=0))


def acquire(out,lane):
    root=out/"long"
    proof=read(root/"prediction-commit.json")
    plan=read(root/"plan.json")
    assert proof["plan_sha256"]==digest(root/"plan.json")
    assert proof["predictions_sha256"]==digest(root/"predictions.npz")
    assert proof["weights_sha256"]==digest(out/"fit/frozen.json")
    home=root/f"lane-{lane}"
    home.mkdir(exist_ok=True)
    with (home/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (home/"run.json").exists() and read(home/"run.json")["completed"]:
            manifest=read(home/"run.json")
            assert manifest["prediction_commit_sha256"]==digest(root/"prediction-commit.json")
            for i in NEW[lane::4]:
                p=home/f"step-{i:04d}"
                verified(p,read(p/"receipt.json"),plan["state_hashes"][str(i)],proof["plan_sha256"])
            return
        frozen=root/"physical"
        if all((frozen/f"step-{i:04d}.json").exists() for i in NEW[lane::4]):
            scene,cfg,_=world_for(long_spec())
            states={i:read(frozen/f"step-{i:04d}.json") for i in NEW[lane::4]}
        else:
            scene,cfg,states,_=trajectory()
        runtime=audit_host()
        guard=smoke_admission()
        assert guard["versions"]==runtime["runtime_versions"]
        variant=initialize_cuda(runtime)
        engine=None
        mark=perf_counter()
        err=None
        done=[]
        def check():
            if perf_counter()-mark>1200 or engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30:
                raise RuntimeError("Dense holdout acquisition resource cap")
        try:
            materials=part_materials(read(ASSETS/"vehicle-receipt.json"),cfg["radio"]["carrier_hz"],"nominal")
            for i in NEW[lane::4]:
                path=home/f"step-{i:04d}"
                key=plan["state_hashes"][str(i)]
                assert physical_hash(states[i])==key
                assert states[i]["configuration_sha256"]==fingerprint(cfg)
                if path.exists():
                    verified(path,read(path/"receipt.json"),key,proof["plan_sha256"])
                else:
                    native,state,ports=compact(cfg,states[i],4)
                    assert len(ports)==64
                    if engine is None:
                        engine=NativeRT(native,check_budget=check)
                        install_actor(engine,scene.vehicle,materials)
                    engine.config=native
                    interim=home/f".step-{i:04d}-{time_ns()}"
                    for actor in state["actors"]:
                        for key_name in ("position_m","rotation_matrix"):
                            actor[key_name]=np.asarray(actor[key_name],dtype=np.float64)
                    row,_=solve(engine,expand_parts(state,scene.vehicle,engine.actors),native,interim,
                                i in (406,412,418,421,440),check)
                    row.update(physical_sha256=key,plan_sha256=proof["plan_sha256"],config_sha256=fingerprint(native))
                    write_json(interim/"receipt.json",row)
                    interim.rename(path)
                    print("new long",i,row["solve_wall_s"],flush=True)
                done.append(i)
        except BaseException as e:
            err=repr(e)
            raise
        finally:
            if engine:
                engine.close()
            write_json(home/"run.json",dict(completed=err is None,failed=err,states=done,
                variant=variant,wall_s=perf_counter()-mark,prediction_commit_sha256=digest(root/"prediction-commit.json")))


def report(out):
    root=out/"long"
    result=root/"result.json"
    if result.exists():
        return
    p=read(root/"prediction-commit.json")
    assert p["predictions_sha256"]==digest(root/"predictions.npz")
    with np.load(root/"predictions.npz",allow_pickle=False) as q:
        predicted,ticks=q["H"],q["ticks"]
    actual=[]
    sources=[]
    for tick in ticks:
        if tick in NEW:
            (source,)=root.glob(f"lane-*/step-{tick:04d}")
        else:
            source=OLD/"long-holdout"/f"step-{tick:04d}"
        receipt=read(source/"receipt.json")
        assert digest(source/"channel.npz")==receipt["CSI_sha256"]
        with np.load(source/"channel.npz",allow_pickle=False) as y:
            actual.append(y["H"][:,0])
        sources.append(dict(step=int(tick),reference=str(source),sha256=receipt["CSI_sha256"],new=bool(tick in NEW)))
    y=np.stack(actual)
    d=dict(H=predicted,raw=y)
    e={k:(abs(v)**2).sum((1,2,3),dtype=np.float64) for k,v in d.items()}
    nmse=(abs(predicted-y)**2).sum((1,2,3),dtype=np.float64)/e["raw"]
    dh,dy=np.diff(predicted,axis=0),np.diff(y,axis=0)
    nd=(abs(dh-dy)**2).sum((1,2,3),dtype=np.float64)/(abs(dy)**2).sum((1,2,3),dtype=np.float64).clip(1e-24)
    phase=[]
    for a,b in zip(predicted,y,strict=True):
        covered=abs(b)>abs(b).max()*.001
        phase.append(float(np.quantile(abs(np.angle((a*b.conj())[covered])),.95))*180/np.pi)
    write_json(result,dict(steps=ticks,native_sources=sources,CSI_NMSE=nmse,unequal_gap_delta_NMSE=nd,
        coherent_power_ratio=e["H"]/e["raw"],phase_P95_deg=phase,
        MRT_deployed=[deployed(a,b) for a,b in zip(y,predicted,strict=True)],raw_MRT=communication(y),
        fresh_postfreeze_solves=len(NEW),old_committed_solves=len(ticks)-len(NEW),
        no_reset_for_physical_rollout=True,predictions_sha256=p["predictions_sha256"],
        scope="1080 consecutive physical ticks; source-matched sparse reference only. Old and new comparison times disclosed separately."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("forecast","capture","report","prepare"))
    p.add_argument("--lane",type=int,choices=range(4))
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    if a.mode=="capture":
        if a.lane is None:
            p.error("capture requires a lane")
        acquire(a.out,a.lane)
    elif a.mode=="prepare":
        _,_,states,_=trajectory()
        root=a.out/"long"
        save_states(root,states,read(root/"plan.json")["state_hashes"])
    else:
        (forecast if a.mode=="forecast" else report)(a.out)
