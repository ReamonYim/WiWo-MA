"""Compare frozen methods over independent Full64 routes and matched branches."""

import numpy as np
import torch

from dcn2_device import pose
from dcn4_city import digest, read, write_json
from ssnaes_v2_field import action_scores, compact_metrics
from ssnaes_v3_field import Evolution
from ssnaes_v3_fit import experiment, load_model, looked_up, proof, propose


def build_estimates(out,row,data,q,d,baseline,nets,radio):
    p,pa,prev,prev_a=baseline
    los,refl,first,higher,*_=data
    absolute=los+refl+first
    methods={"V2-physics":(p,pa),"V2-frozen-neural":(prev,prev_a),
             "recovery":(absolute,first),"mixed":(absolute+higher,first)}
    engine=Evolution(out,row["site"],d)
    model=nets["proposal-32-certified-4"]
    selected=torch.cat([propose(engine,pose(frame),model,32) for frame in q.split(1)])
    fixed=Evolution(out,row["site"],d,32)
    fixed_a=torch.cat([fixed(a)[1] for a in q.split(1)])
    methods.update({"neural-proposal-32":(los+refl+selected,selected),
                    "geometry-budget-32":(los+refl+fixed_a,fixed_a)})
    methods.update({tag:v(data,*radio) for tag,v in nets.items() if v.kind!="proposal"})
    return methods,engine


def actor_metrics(prediction,reference,known):
    threshold=1.e-13
    power=reference.abs().square().mean(-1)
    predicted_power=prediction.abs().square().mean(-1)
    reference_support=power>threshold
    predicted_support=predicted_power>threshold
    paired=known[:-1]&known[1:]
    change=prediction.diff(dim=0)-reference.diff(dim=0)

    def event(flag,guess,energy):
        measured=flag&paired
        reported=guess&paired
        matches=measured&reported
        actual=float((energy*measured).sum())
        n=int(measured.sum())
        m=int(reported.sum())
        return dict(count=n,predicted=m,F1=2*int(matches.sum())/(n+m) if n+m else None,
            energy_recall=float((energy*matches).sum())/actual if actual else None,
            coherent_change_error_energy=float(change[measured].abs().square().sum()))

    a,b=reference_support[:-1],reference_support[1:]
    c,d=predicted_support[:-1],predicted_support[1:]
    denom=float(reference[known].abs().square().sum())
    return dict(birth=event(~a&b,~c&d,power[1:]),death=event(a&~b,c&~d,power[:-1]),
        certified_covered_nmse=float((prediction-reference)[known].abs().square().sum())/denom if denom else None,
        verified_empty_false_links=int((predicted_support&~reference_support&known).sum()),
        verified_empty_false_energy=float(predicted_power[~reference_support&known].sum()),
        unassessed_energy=float(predicted_power[~known].sum()),paired_link_frames=int(paired.sum()))


def metrics(out,row,methods,raw,cert,observed,shared,raw_actor,selected):
    if row["kind"]=="fork":
        source,_=proof(out,row)
        with np.load(source,allow_pickle=False) as z:
            raw200=torch.as_tensor(z["raw200"],device=raw.device)
        references=(("Raw100K",raw),("Raw200K",raw200),("partial_certified",cert.sum(1)))
        return {k:{n:action_scores(h,ref) for n,ref in references} for k,(h,_) in methods.items()}
    scope={}
    mask=shared[...,None]
    for tag,(h,a) in methods.items():
        scope[tag]=dict(raw=compact_metrics(h,raw,rzf=tag in ("V2-physics","recovery","mixed",selected)),
            certified_intersection=compact_metrics(h*mask,cert.sum(1)*mask),
            actor_first=actor_metrics(a,cert[:,3],observed),
            actor_raw_nmse=float((a-raw_actor).abs().square().sum()/raw_actor.abs().square().sum().clamp_min(1.e-30)))
    absolute,first=methods["recovery"]
    source,_=proof(out,row)
    with np.load(source,allow_pickle=False) as r:
        raw_high=torch.as_tensor(r["raw_components"][:,4],device=raw.device)
    scope["diagnostic_oracles"]=dict(
        first_certified_exhaustive_or_resolved=compact_metrics(absolute+(cert[:,3]-first)*observed[...,None],raw),
        raw_first=compact_metrics(absolute+raw_actor-first,raw),
        raw_dynamic=compact_metrics(absolute+raw_actor+raw_high-first,raw),
        information="True target-state fields; attribution only.")
    return scope


@torch.inference_mode()
def evaluate(out):
    path=out/"evaluation.json"
    if path.exists():
        return
    frozen=out/"fit/frozen.json"
    settings=read(frozen)
    d=torch.device("cuda:0")
    nets={k:load_model(out,k,d) for k in settings["models"]}
    jobs=[r for r in read(out/"plan.json")["trajectories"] if r["split"]=="test"]
    results={}
    home=out/"evaluation"
    home.mkdir(exist_ok=True)
    for row in jobs:
        name=row["id"]
        target=home/f"{name}.json"
        if target.exists():
            results[name]=read(target)
            assert results[name]["frozen_sha256"]==digest(frozen)
            continue
        data,y,c,observed,shared,q,radio,raw_actor,_,previous=experiment(out,row,d,old=True)
        methods,engine=build_estimates(out,row,data,q,d,previous,nets,radio)
        numbers=metrics(out,row,methods,y,c,observed,shared,raw_actor,settings["selected"])
        support={}
        for p in sorted((out/"all-actor"/name).glob("*.npz")):
            i=int(p.stem)
            x=pose(q[i:i+1])
            with np.load(p,allow_pickle=False) as z:
                a={k:z[k] for k in ("identity","gain","length")}
            support[p.stem]={str(k):looked_up(engine,x,a,k) for k in (8,16,32,64)}
        results[name]=dict(methods=numbers,coverage=support,kind=row["kind"],frozen_sha256=digest(frozen))
        write_json(target,results[name])
        print("evaluate",name,flush=True)
    write_json(path,dict(frozen_sha256=digest(frozen),results=results,device=torch.cuda.get_device_name(d),
        certified_scope="Only the resolved link intersection and partial certificates. Branches use three separate references."))


@torch.inference_mode()
def historical(out):
    from ssnaes_v3_common import V1
    from ssnaes_v3_runtime import predict_function

    result=out/"historical-101.json"
    if result.exists():
        return
    device=torch.device("cuda:0")
    source=V1/"dataset/episode-15.npz"
    with np.load(source,allow_pickle=False) as data:
        packets=torch.as_tensor(data["packet"][:101],device=device)
        truth=torch.as_tensor(data["H"][:101],device=device)
    methods={}
    for name in ("physics-v2","recovery","mixed"):
        field,_=predict_function(out,"v3-00",name,device)
        h=torch.cat([field(p) for p in packets.split(1)])
        methods[name]=compact_metrics(h,truth,rzf=True)
    write_json(result,dict(raw_source_sha256=digest(source),freeze_sha256=digest(out/"fit/frozen.json"),results=methods,
        scope="Historical V1 101-frame joint dynamic cohort. Diagnostic only, originally used in V1 study."))
