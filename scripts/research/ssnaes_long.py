"""Freeze predictions from one reset and verify sparse native long-rollout points."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_capture import physical_hash, smoke_admission
from dcn2_mechanics import packet_rows
from dcn4_city import digest, read, write_json
from dcn_data import Planes
from dcn_env import communication
from pnwo_anchor_kernels import deployed
from nwt_cost_probe import solve
from pnwo_cir_capture import compact
from pnwo_dynamic_corpus import ASSETS
from ssnaes_domain import OUT, STEP, targets, world_for
from ssnaes_pack import init_book
from ssnaes_runtime import ResidentEvolution
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.native_rt import NativeRT


def run(out):
    folder=out/"long-holdout"
    folder.mkdir(exist_ok=True)
    if (folder/"result.json").exists():
        raise FileExistsError(folder/"result.json")
    stats=read(out/"fit/episodes-12/fit.json")
    assert digest(out/"fit/episodes-12/weights.pt")==stats["weights_sha256"]
    tag=read(out/"plans/episode-15.json")["spec"]
    spec=dict(tag,phase=3.484,id="long-heldout",start_tick=77,motion_scale=.55)
    scene,cfg,world=world_for(spec)
    start_tick=spec["start_tick"]
    world.advance_to(start_tick*STEP)
    selection={0,10,20,50,100,200,350,400,415,431,450,500,700,850,1000,1080}
    cases={}
    packets=[]
    for step in range(max(selection)+1):
        tick=start_tick+step
        if step:
            cmd=targets(cfg,spec,tick-1) if (tick-1)%10==0 else []
            p=world.apply(cmd,tick*STEP)
        else:
            p=world.state()
        packets.append(packet_rows([p])[0])
        if step in selection:
            cases[step]=p
    lock=dict(state_sha256={str(k):physical_hash(v) for k,v in cases.items()},
              model=stats["weights_sha256"],samples=sorted(selection),step_seconds=STEP,
              one_anchor_at_step0=True, same_known_route=spec["item"]["route_sha256"])
    plan=folder/"plan.json"
    if plan.exists():
        assert read(plan)==lock
    else:
        write_json(plan,lock)
    host=audit_host()
    guard=smoke_admission()
    assert host["runtime_versions"]==guard["versions"]
    variant=initialize_cuda(host)
    t0=perf_counter()
    engine=None

    def check():
        if perf_counter()-t0>1300 or engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30:
            raise RuntimeError("Long sparse reference resource budget")

    def acquire(step):
        nonlocal engine
        destination=folder/f"step-{step:04d}"
        if destination.exists():
            proof=read(destination/"receipt.json")
            assert proof["physical_sha256"]==lock["state_sha256"][str(step)]
            assert digest(destination/"channel.npz")==proof["CSI_sha256"]
            with np.load(destination/"channel.npz",allow_pickle=False) as data:
                return data["H"][:,0],proof
        native, state,_=compact(cfg,cases[step],4)
        if engine is None:
            engine=NativeRT(native,check_budget=check)
            materials=part_materials(read(ASSETS/"vehicle-receipt.json"),native["radio"]["carrier_hz"],"nominal")
            install_actor(engine,scene.vehicle,materials)
        engine.config=native
        dest=folder/f".step-{step:04d}-{os.getpid()}"
        proof,y=solve(engine,expand_parts(state,scene.vehicle,engine.actors),native,dest,
                      step in (0,415,431,1000,1080),check)
        proof["physical_sha256"]=lock["state_sha256"][str(step)]
        write_json(dest/"receipt.json",proof)
        dest.rename(destination)
        print("actual",step,round(proof["solve_wall_s"],3),flush=True)
        return y[:,0],proof

    try:
        h0,r0=acquire(0)
        anchor=out/"dataset/long-heldout-anchor.npz"
        catalog=Planes(read(folder/"step-0000/native-config.json"))
        if not anchor.exists():
            np.savez_compressed(anchor,H0=h0,initial_packet=np.stack(packets[:1]),
                                **init_book(folder/"step-0000",catalog))
        record=folder/"predictions.npz"
        frozen=folder/"prediction-commit.json"
        if frozen.exists():
            q=read(frozen)
            assert digest(record)==q["prediction_sha256"] and q["model_sha256"]==lock["model"]
            with np.load(record,allow_pickle=False) as f:
                predicted={k:f[k] for k in f.files}
        else:
            predicted={}
            for method in ("absolute","cir","recurrent","hybrid","v4"):
                selected=[h0]
                with ResidentEvolution(out,episode="long-heldout",method=method) as model:
                    model.reset(1)
                    for j,p in enumerate(packets[1:],1):
                        if j in selection:
                            selected.append(model.query(p[None],full=True)[0])
                        else:
                            model.query(p[None])
                predicted[method]=np.stack(selected)
                print("forecast",method,len(packets)-1,flush=True)
            np.savez_compressed(record,**predicted)
            write_json(frozen,dict(prediction_sha256=digest(record),model_sha256=lock["model"],
                                anchor_sha256=digest(anchor),online_lookahead_RT=0))
        truth=[h0]
        receipts={"0":r0}
        for i in sorted(selection-{0}):
            y,r=acquire(i)
            truth.append(y)
            receipts[str(i)]=r
        truth=np.stack(truth)
        true=np.diff(truth,axis=0)
        actual=communication(truth)
        report={}
        for tag, estimate in predicted.items():
            p=np.diff(estimate,axis=0)
            theta=abs(np.angle((truth.conj()*estimate).reshape(len(truth),-1).sum(-1)))*180/np.pi
            report[tag]=dict(observed_NMSE=((abs(truth-estimate)**2).sum((1,2,3))/(abs(truth)**2).sum((1,2,3))),
                absolute_delta_error=(abs(p-true)**2).sum((1,2,3)),
                sparse_delta_NMSE=(abs(p-true)**2).sum((1,2,3))/(abs(true)**2).sum((1,2,3)).clip(1e-30),
                coherent_projection_phase_deg=theta,deployed=[deployed(x,y) for x,y in zip(truth,estimate,strict=True)])
        write_json(folder/"result.json",dict(times=sorted(selection),propagation=report,native_MRT=actual,
                   native_receipts=receipts,variant=variant,wall_s=perf_counter()-t0,
                   physically_propagated_steps=len(packets)-1,trajectory_resets=0,
                   true_reference_after_freeze=len(selection)-1,model_may_see_only_reset_anchor=True,
                   scope="Sparse native reference points through one uninterrupted legal history. Intermediate steps have no native labels."))
    finally:
        if engine:
            engine.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
