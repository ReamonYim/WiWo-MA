"""Repeat two frozen Actor-present event groups and certify an independent field."""

import argparse
import fcntl
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_capture import ARMS, OUT, read, smoke_admission
from nwt_cost_probe import solve
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from wiwo_ma.neural_sim_v3.native import audit_host, digest, initialize_cuda, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor
from wiwo_ma.platform.config import fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT

GROUPS=("pair-10","pair-12")


def archive(out,group):
    plan=read(out/"plan.json")
    find=next(x for x in plan["groups"] if x["group"]==group)
    native=out/"native"/f"lane-{find['lane']}"
    return find,{a:native/f"{group}-{a}-1" for a in ARMS}


def capture(out,group):
    orig,inputs=archive(out,group)
    folder=out/"probe-200k"/group
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _capture(out,folder,orig,inputs)


def _capture(out,folder,orig,inputs):
    guard=smoke_admission()
    info=audit_host()
    assert info["runtime_versions"]==guard["versions"]
    variant=initialize_cuda(info)
    scene=DynamicScenes(ASSETS,"full64")
    scene.configuration(orig["item"])
    engine=None
    start=perf_counter()
    cases={}

    def check():
        if perf_counter()-start>900 or (engine is not None and
                                      engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30):
            raise RuntimeError("Reference diagnostic resource limit")

    status="failed"
    try:
        for arm,origin in inputs.items():
            receipt=read(origin/"receipt.json")
            config=read(origin/"native-config.json")
            config["rt"]["samples_per_src"]=200_000
            config=validate(config)
            state=read(origin/"physical-state.json")
            for actor in state["actors"]:
                actor["rotation_matrix"]=np.asarray(actor["rotation_matrix"],dtype=np.float64)
                actor["position_m"]=np.asarray(actor["position_m"],dtype=np.float64)
            if (folder/arm).exists():
                prior=read(folder/arm/"receipt.json")
                assert prior["original_sha256"]==receipt["CSI_sha256"]
                assert prior["CSI_sha256"]==digest(folder/arm/"channel.npz")
                assert all(r["sha256"]==digest(folder/arm/p) for p,r in prior["paths"].items())
                cases[arm]=prior
                continue
            if engine is None:
                engine=NativeRT(config,check_budget=check)
                install_actor(engine,scene.vehicle,read(out/"materials.json"))
            engine.config=config
            r=expand_parts(dict(state,configuration_sha256=fingerprint(config)),scene.vehicle,engine.actors)
            dst=folder/f".{arm}-{os.getpid()}"
            evidence,_=solve(engine,r,config,dst,True,check)
            evidence["original_sha256"]=receipt["CSI_sha256"]
            evidence["target_physical_hash"]=receipt["physical_sha256"]
            write_json(dst/"receipt.json",evidence)
            dst.rename(folder/arm)
            cases[arm]=evidence
            print(orig["group"],arm,evidence["solve_wall_s"],flush=True)
        status="completed"
    finally:
        if engine:
            engine.close()
        write_json(folder/"run.json",dict(status=status,records=cases,variant=variant,wall_s=perf_counter()-start,
                   allocated_gpu=os.environ["CUDA_VISIBLE_DEVICES"],sources=guard["native_rt_sha256"]))


def evaluate(out):
    from dcn_env import communication
    from nwt_native_support import SpecularFaces
    from nwt_reference_convergence import load_solve,path_rows
    from pnwo_dynamic_dataset import DEFAULT_HIT
    from pnwo_high_order import FirstHit,Mesh
    from pnwo_identity_study import keyed_rows,reconstruct
    from pnwo_reference import attribution
    from wiwo_ma.platform.config import frequency_offsets

    pathname=out/"reference-audit.json"
    if pathname.exists():
        raise FileExistsError(pathname)
    start=perf_counter()
    results=[]
    mesh=catalog=None
    for group in GROUPS:
        plan,orig=archive(out,group)
        probe=out/"probe-200k"/group
        assert read(probe/"run.json")["status"]=="completed"
        records=[];sets=[]
        for arm,path in orig.items():
            c,a,last=load_solve(path,read(path/"receipt.json"))
            _,b,new=load_solve(probe/arm,read(probe/arm/"receipt.json"))
            f=frequency_offsets(c)
            x,y=keyed_rows(last),keyed_rows(new)
            before=read(path/"physical-state.json")
            if catalog is None:
                mesh=Mesh(c,FirstHit(DEFAULT_HIT),"full64")
                catalog=SpecularFaces(c,ASSETS)
            sets.extend((set(x),set(y)))
            causes,_=attribution((a,path_rows(last)),(b,path_rows(new)),f)
            records.append(dict(state=before,a=a[:,0],b=b[:,0],causes=causes,arm=arm))
        bank=set.union(*sets)
        cert=[]
        for row in records:
            physical=reconstruct(bank,row["state"],c,catalog,mesh,f)
            built=np.zeros_like(row["a"],dtype=np.complex128)
            represented=set()
            for key,ray in physical.items():
                u,_,tx=key[0]
                vertices=tuple(np.rint(ray["positions"][1:-1].ravel()*1e5).astype(int))
                # Independent reconstruction keeps a single ray for the same
                # stationary geometry AND material; raw slots remain intact.
                att=tuple(np.rint(np.asarray(ray["materials"]).ravel()*1e5).astype(int))
                identity=(u,tx,vertices,att)
                if identity in represented:
                    continue
                represented.add(identity)
                built[u,tx]+=ray["coeff"]*np.exp(-2j*np.pi*ray["length"]/299792458.*f)
            row["c"]=built
            cert.append(dict(arm=row["arm"],raw_union=len(bank),validated_keys=len(physical),
                             independent_fields=len(represented),
                             causes=row["causes"]))
            print("certified",group,row["arm"],len(represented),flush=True)
        a,b,c=(np.stack([r[k] for r in records]) for k in ("a","b","c"))

        def nmse(p,q):
            return (abs(p-q)**2).sum((1,2,3))/(abs(q)**2).sum((1,2,3)).clip(1e-30)

        def delta(x):
            return x[1:]-x[:1]

        ra,rb,rc=map(communication,(a,b,c))
        utility={"100k":ra,"200k":rb,"finite_geometry_union":rc}
        intervals={k:[float(x) for x in v-v[:1]] for k,v in utility.items()}
        spread=abs((ra-ra[0])-(rb-rb[0]))
        gap=float(np.sort(ra)[-1]-np.sort(ra)[-2])
        order=np.argsort(ra)[::-1]
        results.append(dict(group=group,event=plan["item"]["event"],phased_reconstruction=cert,
            csi_200k_vs_100k=nmse(b,a),delta_200k_vs_100k=nmse(delta(b),delta(a)),
            finite_vs_100k=nmse(c,a),finite_delta_vs_100k=nmse(delta(c),delta(a)),
            selected={k:ARMS[int(v.argmax())] for k,v in utility.items()}, rates=utility,
            relative_to_control=intervals,rank_spearman_100k_200k=float(np.corrcoef(ra.argsort().argsort(),rb.argsort().argsort())[0,1]),
            top2_gap_100k=gap,control_relative_disagreement=spread,
            top2_gap_le_sum_of_budget_differences=bool(gap<=spread[order[:2]].sum()),
            regret_for_100k_choice_vs_200k=float(rb.max()-rb[ra.argmax()])))
    write_json(pathname,dict(groups=results,wall_s=perf_counter()-start,
               protocol="Same frozen pose groups, same seed, unchanged native archives. Independently validate finite visible geometry using union of native path IDs from all arms and both budgets. Finite union uses Jones calculation, one mode per stationary vertices and material, and does not guarantee the full physical solution."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("capture","evaluate"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--group",choices=GROUPS)
    a=p.parse_args()
    if a.op=="capture":
        capture(a.out,a.group)
    else:
        evaluate(a.out)
