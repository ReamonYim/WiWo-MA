"""Frozen native trajectory audit and greedy .4 s closed-loop counterfactuals."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_capture import smoke_admission
from dcn2_long import states as scoped_trajectory
from dcn2_mechanics import CertifiedWorld, packet_rows
from dcn3_capture import OUT, read
from dcn3_runtime import Resident
from nwt_cost_probe import solve
from pnwo_anchor_kernels import deployed
from pnwo_cir_capture import compact
from wiwo_ma.neural_sim_v3.native import audit_host,digest,initialize_cuda,write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts,install_actor
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target


def produce(out,lane):
    spec=read(out/"holdout-plan.json")
    checkpoint=out/"model-learn/frozen.pt"
    source=read(checkpoint.parent/"fit.json")
    assert digest(checkpoint)==source["checkpoint_sha256"]
    scene,cfg,frames=scoped_trajectory(spec)
    r=out/"holdout"/lane
    r.mkdir(parents=True,exist_ok=True)
    joint={}
    with Resident(out/"dataset",checkpoint,mesh=out/"actor-bvh.npz") as model:
        if lane=="trajectory":
            keys=list(frames)
            h=model.query(packet_rows([frames[k] for k in keys]),full=True)
            records=dict(zip(keys,h,strict=True))
        else:
            world=CertifiedWorld(cfg,scene.vehicle)
            edge=spec["occluded_witness"][0]
            start=np.floor((edge-.05)*10)/10
            world.advance_to(start)
            station=cfg["base_stations"][0]
            records={}
            for event in range(2):
                base=world.snapshot()
                target=round(world.time+.40,2)
                keys=[];children=[]
                actions=[]
                for j,spd in enumerate([0.,.003,-.004,.009]):
                    world.restore(base)
                    command=[] if j==0 else [constrained_target(cfg,station["id"],station["panels"][k]["id"],
                                                                 [spd*(-1)**k,0,0],[0,0,(-1)**k*.30*spd])
                                                for k in (1,6,10,15)]
                    state=world.apply(command,target)
                    key=f"step-{event:02d}-arm-{j}"
                    frames[key]=state
                    keys.append(key)
                    children.append(world.snapshot())
                    actions.append(command)
                values=model.query(packet_rows([frames[k] for k in keys]),full=True)
                merits=np.array([deployed(h,h) for h in values])
                selection=int(merits.argmax())
                records.update(zip(keys,values,strict=True))
                world.restore(children[selection])
                joint[str(event)]=dict(arms=keys,selected=selection,rewards=merits,actions=actions,target_s=target)
    # Freeze policy decisions and predicted fields before any new native solve.
    challenge=r/"frozen-policy.json"
    if challenge.exists():
        prior=read(challenge)
        assert prior["checkpoint_sha256"]==digest(checkpoint) and list(prior["cases"])==list(records)
        assert digest(r/"predictions.npz")==prior["prediction_sha256"]
        with np.load(r/"predictions.npz",allow_pickle=False) as f:
            for key,h in records.items():
                np.testing.assert_array_equal(h,f[key])
    else:
        np.savez_compressed(r/"predictions.npz",**records)
        write_json(challenge,dict(checkpoint_sha256=digest(checkpoint),selected=joint,
                                  cases={k:float(frames[k]["timestamp"]) for k in records},
                                  route_sha256=spec["item"]["route_sha256"],prediction_sha256=digest(r/"predictions.npz")))
    return scene,cfg,frames,records,joint,r


def acquire(out,lane):
    scene,cfg,frames,records,plans,root=produce(out,lane)
    smoke=smoke_admission()
    hardware=audit_host()
    assert hardware["runtime_versions"]==smoke["versions"]
    variant=initialize_cuda(hardware)
    engine=None
    started=perf_counter()
    notes={}
    def check():
        if perf_counter()-started>900 or (engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30):
            raise RuntimeError("Independent native safety cap")
    try:
        for tag,h in records.items():
            state=frames[tag]
            path=root/tag
            if path.is_dir():
                note=read(path/"receipt.json")
                assert note["CSI_sha256"]==digest(path/"channel.npz")
                with np.load(path/"channel.npz",allow_pickle=False) as f:
                    y=f["H"]
            else:
                native,s,_=compact(cfg,state,4)
                if engine is None:
                    engine=NativeRT(native,check_budget=check)
                    install_actor(engine,scene.vehicle,read(out/"materials.json"))
                engine.config=native
                trial=root/f".{tag}-{os.getpid()}"
                note,y=solve(engine,expand_parts(s,scene.vehicle,engine.actors),native,trial,True,check)
                write_json(trial/"physical-state.json",state)
                write_json(trial/"receipt.json",note)
                trial.rename(path)
            actual=y[:,0]
            mask=(abs(actual)>abs(actual).max()*1e-4)&(abs(h)>abs(actual).max()*1e-4)
            phase=np.abs(np.angle((h*actual.conj())[mask]))*180/np.pi
            witness=False
            for file in path.glob("paths-*.npz"):
                with np.load(file) as rays:
                    direct=(rays["user"]==0)&(rays["tx_port"]==60)&(np.count_nonzero(rays["interaction_types"],axis=1)==0)
                    witness |= bool(direct.any())
            note.update(csi_nmse=float((abs(h-actual)**2).sum()/(abs(actual)**2).sum()),
                        phase_deg_p95=float(np.quantile(phase,.95)) if len(phase) else None,
                        native_probe_link_los=witness,deployed_rate=deployed(actual,h),
                        reference_rate=deployed(actual,actual))
            notes[tag]=note
            print(lane,tag,note["solve_wall_s"],note["csi_nmse"],flush=True)
        chance={}
        for n,p in plans.items():
            ranking=[notes[s]["reference_rate"] for s in p["arms"]]
            choice=p["selected"]; field=notes[p["arms"][choice]]["deployed_rate"]
            chance[n]=dict(**p,native_rates=ranking,
                           action_regret=max(ranking)-ranking[choice],
                           same_action_beam_regret=ranking[choice]-field,
                           predictor_overoptimism=float(p["rewards"][choice]-field),
                           chosen_deployed=field,
                           spearman=float(np.corrcoef(np.argsort(np.argsort(ranking)),np.argsort(np.argsort(p["rewards"])))[0,1]))
        temporal=None
        if lane=="trajectory":
            original=np.stack([np.load(root/k/"channel.npz")["H"][:,0] for k in records])
            predicted=np.stack(list(records.values()))
            delta=np.diff(original,axis=0)
            estimate=np.diff(predicted,axis=0)
            def time_corr(value):
                a=value[:-1].reshape(len(value)-1,-1)
                b=value[1:].reshape(len(value)-1,-1)
                return (a.conj()*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)).clip(1e-30)
            raw_c=time_corr(original)
            estimated=time_corr(predicted)
            temporal=dict(whole_path_s=[float(frames[k]["timestamp"]) for k in records],
                          adjacent_normalized_correlation_abs_native=abs(raw_c),
                          adjacent_normalized_correlation_abs_predicted=abs(estimated),
                          adjacent_correlation_phase_error_deg=abs(np.angle(estimated*raw_c.conj()))*180/np.pi,
                          adjacent_delta_energy=(abs(delta)**2).sum((1,2,3)),
                          delta_nmse=(abs(delta-estimate)**2).sum((1,2,3))/(abs(delta)**2).sum((1,2,3)).clip(1e-30))
        write_json(root/"result.json",dict(variant=variant,device=hardware["cuda_visible_devices"],wall_s=perf_counter()-started,
                   model_sha256=digest(out/"model-learn/frozen.pt"),policy_sha256=digest(root/"frozen-policy.json"),
                   cases=notes,decisions=chance,temporal=temporal,policy_RT_before_choice=0,normal_speed=True))
    finally:
        if engine:
            engine.close()


def compare_frozen(out):
    output = out / "holdout" / "paired-models.json"
    if output.exists():
        raise FileExistsError(output)
    selected = {}
    for model_name in ("model-mesh", "model-v2", "model-high"):
        checkpoint = out / model_name / "frozen.pt"
        fit = read(checkpoint.parent / "fit.json")
        assert fit["checkpoint_sha256"] == digest(checkpoint)
        with Resident(out / "dataset", checkpoint, mesh=out / "actor-bvh.npz") as field:
            blocks = {}
            for lane in ("trajectory", "policy"):
                root = out / "holdout" / lane
                frozen = read(root / "result.json")
                tags = list(frozen["cases"])
                states = [read(root / tag / "physical-state.json") for tag in tags]
                prediction = field.query(packet_rows(states), full=True)
                cases = {}
                for h, tag in zip(prediction, tags, strict=True):
                    receipt = frozen["cases"][tag]
                    path = root / tag / "channel.npz"
                    assert digest(path) == receipt["CSI_sha256"]
                    with np.load(path, allow_pickle=False) as data:
                        native = data["H"][:, 0]
                    cases[tag] = dict(csi_nmse=float((abs(h - native)**2).sum() / (abs(native)**2).sum()),
                                      deployed_rate=deployed(native, h), native_rate=receipt["reference_rate"],
                                      predicted_rate=deployed(h, h))
                decisions = {}
                for k, decision in frozen["decisions"].items():
                    arms = [cases[t] for t in decision["arms"]]
                    chosen = max(range(len(arms)), key=lambda i: arms[i]["predicted_rate"])
                    native = arms[chosen]["native_rate"]
                    real = arms[chosen]["deployed_rate"]
                    decisions[k] = dict(chosen=chosen, action_regret=max(x["native_rate"] for x in arms)-native,
                                        beam_regret=native-real, deployed_rate=real)
                blocks[lane] = dict(cases=cases, decisions=decisions)
            selected[model_name] = dict(checkpoint_sha256=digest(checkpoint), blocks=blocks)
    write_json(output, dict(models=selected,
        scope="Frozen models on the identical post-freeze endpoints. Policy alternatives share the original pilot's chosen history."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("lane",choices=("trajectory","policy","compare"))
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    if a.lane=="compare":
        compare_frozen(a.out)
    else:
        acquire(a.out,a.lane)
