"""Construct cross-action finite support and score the same frozen field on it."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

import dcn2_reference as native
from dcn2_capture import ARMS
from dcn2_mechanics import packet_rows
from dcn3_capture import OUT,ASSETS,read
from dcn3_runtime import Resident
from nwt_native_support import SpecularFaces
from nwt_reference_convergence import load_solve
from pnwo_anchor_kernels import deployed
from pnwo_dynamic_dataset import DEFAULT_HIT
from pnwo_high_order import FirstHit,Mesh
from pnwo_identity_study import keyed_rows,reconstruct
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import frequency_offsets

GROUPS=("cert-12","cert-14")


def compare(out):
    started=perf_counter()
    tables=[]
    reusable=None
    for group in GROUPS:
        _,orig=native.archive(out,group)
        ext=out/"probe-200k"/group
        assert read(ext/"run.json")["status"]=="completed"
        acts=[]
        for a,path in orig.items():
            c,h,f=load_solve(path,read(path/"receipt.json"))
            _,b,g=load_solve(ext/a,read(ext/a/"receipt.json"))
            H=keyed_rows(f); B=keyed_rows(g)
            state=read(path/"physical-state.json")
            acts.append(dict(H100=h[:,0],H200=b[:,0],path_keys=H.keys()|B.keys(),state=state,arm=a,
                             raw_count_100=sum(len(q) for q in H.values()),raw_count_200=sum(len(q) for q in B.values())))
        atlas=set().union(*(a["path_keys"] for a in acts))
        if reusable is None:
            reusable=SpecularFaces(c,ASSETS),Mesh(c,FirstHit(DEFAULT_HIT),"full64")
        cart,bvh=reusable
        f=frequency_offsets(c)
        states=[]
        for row in acts:
            physical=reconstruct(atlas,row["state"],c,cart,bvh,f)
            built=np.zeros_like(row["H100"],dtype=np.complex128)
            footprints=set()
            for ident,ray in physical.items():
                u,_,tx=ident[0]
                # Preserve an independent contribution per certified
                # stationary trajectory and material. Do not alter native
                # multiplicity records, which remain separate engineering refs.
                tag=(u,tx,tuple(np.rint(ray["positions"][1:-1].ravel()*1e5).astype(int)),
                           tuple(np.rint(np.asarray(ray["materials"]).ravel()*1e5).astype(int)))
                if tag in footprints:
                    continue
                footprints.add(tag)
                built[u,tx]+=ray["coeff"]*np.exp(-2j*np.pi*ray["length"]/299792458.*f)
            row["finite"]=built.astype(np.complex64)
            states.append(dict(arm=row["arm"],candidate_set=len(atlas),verified=len(physical),
                               independent_multiplicity=len(footprints),raw_count_100=row["raw_count_100"],
                               raw_count_200=row["raw_count_200"],unresolved_keys=len(atlas)-len(physical)))
            print("finite",group,row["arm"],len(footprints),flush=True)
        packed=packet_rows([r["state"] for r in acts])
        spec=next(x for x in read(out/"plan.json")["groups"] if x["group"]==group)
        with Resident(out/"dataset",out/"model-learn/frozen.pt",site=spec["site"],
                      mesh=out/"actor-bvh.npz") as worker:
            prediction=worker.query(packed,full=True)
        H={k:np.stack([r[k] for r in acts]) for k in ("H100","H200","finite")}
        choice=int(np.argmax([deployed(h,h) for h in prediction]))
        metrics={}
        for k,h in H.items():
            hrate=np.array([deployed(x,x) for x in h])
            q=np.diff(h[[0,1,0,2,0,3]],axis=0)[::2]
            p=prediction[1:]-prediction[:1]
            metrics[k]=dict(
                csi_nmse=(abs(h-prediction)**2).sum((1,2,3))/(abs(h)**2).sum((1,2,3)),
                delta_nmse=(abs(q-p)**2).sum((1,2,3))/(abs(q)**2).sum((1,2,3)).clip(1e-30),
                absolute_delta_error=(abs(q-p)**2).sum((1,2,3)),
                ideal=hrate,chosen=choice,best=int(hrate.argmax()),
                action_regret=float(hrate.max()-hrate[choice]),
                beam_regret=float(hrate[choice]-deployed(h[choice],prediction[choice])))
        score={k:v["ideal"] for k,v in metrics.items()}
        dis=np.abs((score["H100"]-score["H100"][0])-(score["H200"]-score["H200"][0]))
        top=np.argsort(score["H100"])[-2:]
        gap=float(np.diff(score["H100"][top])[0])
        reference_delta=lambda x:x[1:]-x[:1]
        a,b,c=[reference_delta(H[k]) for k in ("H100","H200","finite")]
        n=(abs(a)**2).sum((1,2,3)).clip(1e-30)
        tables.append(dict(group=group,arms=states,ref_scores=metrics,within_gap=bool(gap<=dis[top].sum()),
                           top2_gap_100k=gap,per_arm_budget_reward_disagreement=dis,
                           top={k:ARMS[v["best"]] for k,v in metrics.items()},
                           H200_minus_H100_delta_nmse=(abs(b-a)**2).sum((1,2,3))/n,
                           finite_minus_H100_delta_nmse=(abs(c-a)**2).sum((1,2,3))/n))
    write_json(out/"reference-audit.json",dict(groups=tables,wall_s=perf_counter()-started,
               protocol="Same seed and all four mechanical arms, shared exact finite candidate union; independent paths selected from both budgets and candidate union. Unresolved modes and raw artifacts preserved."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("capture","evaluate"))
    p.add_argument("--group",choices=GROUPS)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    if a.op=="capture":
        native.capture(a.out,a.group)
    else:
        compare(a.out)
