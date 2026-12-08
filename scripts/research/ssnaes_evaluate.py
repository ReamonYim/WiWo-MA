"""Evaluate true free-running episodes, teacher diagnostics and action rankings."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn4_city import digest, read, write_json
from dcn_fit import rate
from ssnaes_model import run_field, sq
from ssnaes_physics import InitialCIR, OUT, SceneBase
from ssnaes_train import episode, load


def meter(x):
    a=np.asarray(x,dtype=float)
    return dict(n=len(a),mean=a.mean(),median=np.median(a),p95=np.quantile(a,.95),p99=np.quantile(a,.99))


def quant(x):
    return meter(x.detach().cpu().numpy())


def rzf(actual,estimate):
    H,Z=(v.movedim(-1,1).to(torch.complex128) for v in (actual,estimate))
    hh=Z.adjoint()
    beta=1e-8*Z.shape[-2]
    gram=Z@hh+beta*torch.eye(Z.shape[-2],device=H.device)
    Beam=torch.linalg.solve(gram,Z).adjoint()
    weight=Beam/Beam.norm(dim=-2,keepdim=True).clamp_min(1e-15)
    covariance=(H@weight).abs().square()/Z.shape[-2]
    gain=covariance.diagonal(dim1=-2,dim2=-1)
    interf=(covariance.sum(-1)-gain).clamp_min(0.)
    sinr=gain/(interf+1e-8)
    r=torch.log2(1.+sinr).mean(1)
    return dict(sum_rate=r.sum(-1),min_rate=r.min(-1).values,mean_beam_gain=gain.mean((1,2)),
                mean_SINR=sinr.mean((1,2)),mean_interference=interf.mean((1,2)))


def score(h,y,with_rzf=False):
    n=sq(h-y).sum((1,2,3))
    power=sq(y).sum((1,2,3))
    nme=n/power.clamp_min(1e-30)
    delta_h=h[1:]-h[:-1]
    delta_y=y[1:]-y[:-1]
    e=sq(delta_h-delta_y).sum((1,2,3))
    truth_energy=sq(delta_y).sum((1,2,3))
    nd=e/truth_energy.clamp_min(1e-24)
    mixed=h*y.conj()
    mask=(y.abs()>y.abs().amax((1,2,3),keepdim=True)*1e-3)
    yhat=rate(y,h)
    actual=rate(y,y)
    own=rate(h,h)
    floor=sq(y).mean(-1).amax((1,2),keepdim=True)*1e-6
    visible=sq(y).mean(-1)>floor
    predicted=sq(h).mean(-1)>floor
    active=visible[1:]&~visible[:-1]
    guess=predicted[1:]&~predicted[:-1]
    active_ok=(active&guess).sum()
    hidden_birth=2*active_ok/(active.sum()+guess.sum()).clamp_min(1)
    death=visible[:-1]&~visible[1:]
    guess_death=predicted[:-1]&~predicted[1:]
    hidden_death=2*(death&guess_death).sum()/(death.sum()+guess_death.sum()).clamp_min(1)
    correlated=(mixed.sum((1,2,3)).abs()/(sq(h).sum((1,2,3))*power).sqrt().clamp_min(1e-20))
    phase_abs=abs(torch.angle(mixed[mask]))*180/torch.pi
    change_mask=(delta_y.abs()>delta_y.abs().amax((1,2,3),keepdim=True)*1e-3)
    phase_delta=abs(torch.angle((delta_h*delta_y.conj())[change_mask]))*180/torch.pi
    spectrum = None
    if with_rzf:
        rzf_est,rzf_raw=[{k:torch.cat([x[k] for x in items]) for k in items[0]}
                         for items in ([rzf(t,p) for t,p in zip(y.split(8),h.split(8),strict=True)],
                                       [rzf(t,t) for t in y.split(8)])]
        spectrum={k:quant(p) for k,p in rzf_est.items()}
        spectrum["raw"]={k:quant(p) for k,p in rzf_raw.items()}
        spectrum["beam_regret"]=quant(rzf_raw["sum_rate"]-rzf_est["sum_rate"])
    slices={}
    for k in (1,10,20,50,100,200):
        if k<len(h):
            slices[str(k)]=dict(CSI_NMSE=float(nme[k]),delta_NMSE=float(nd[k-1]),
                                channel_correlation=float(correlated[k]),gain_ratio=float(sq(h[k]).sum()/power[k]),
                                deployed_MRT=float(yhat[k].sum()),native_MRT=float(actual[k].sum()))
    partition={}
    for name, z in (("below_5e-7",truth_energy<5e-7),("above_5e-7",truth_energy>=5e-7)):
        if bool(z.any()):
            partition[name]=dict(NMSE=quant(nd[z]),absolute=quant(e[z]))
    return dict(CSI_global=float(n.sum()/power.sum()),CSI=quant(nme),delta_NMSE=quant(nd),delta_absolute=quant(e),
                delta_raw_energy=quant(truth_energy),delta_partitions=partition,
                phase_P95_deg=float(torch.quantile(phase_abs,.95)) if phase_abs.numel() else None,
                delta_phase_P95_deg=float(torch.quantile(phase_delta,.95)) if phase_delta.numel() else None,
                correlation=quant(correlated),gain_ratio=quant(sq(h).sum((1,2,3))/power),
                weak_false_link_power=float((sq(h).mean(-1)*~visible).sum()),
                active_link_counts=dict(false=int((predicted&~visible).sum()),missing=int((visible&~predicted).sum()),
                    native_births=int(active.sum()),native_deaths=int(death.sum()),birth_F1=float(hidden_birth),death_F1=float(hidden_death)),
                MRT=dict(deployed=quant(yhat.sum(-1)),native=quant(actual.sum(-1)),own=quant(own.sum(-1)),
                    min_rate=quant(yhat.min(-1).values),beam_regret=quant(actual.sum(-1)-yhat.sum(-1))),
                RZF=spectrum,horizons=slices,per_step=dict(CSI=nme.tolist(),delta=nd.tolist(),
                    native_rate=actual.sum(-1).tolist(), deployed_rate=yhat.sum(-1).tolist()))


def evaluate_field(count, out, d, labels):
    a,b,e,h,configs=load(out,count,d)
    table={}
    for r in labels:
        args, truth = episode(out,r,d)
        n=r["steps"]
        args=(*[x[:n] for x in args[:-1]],args[-1])
        truth=truth[:n]
        physical=run_field(b,a,*args,configs["nominal"],method="v4")
        cir=run_field(b,a,*args,configs["nominal"],method="cir")
        initial=truth[0]
        candidates={"v4":physical,"cir":cir,"frozen_reset":initial.expand_as(truth)}
        for model,net in (("absolute",b),("recurrent",b),("experts",e),("hybrid",h)):
            if model not in configs["methods"]:
                continue
            method="recurrent" if model=="experts" else model
            candidates[model]=run_field(net,a,*args,configs["nominal"],method=method,initial=initial)
        if count==12:
            candidates["teacher_recurrent"]=run_field(b,a,*args,configs["nominal"],method="recurrent",
                                                     initial=initial,truth=truth,teacher=True)
        scores={name:score(z,truth,with_rzf=count==12 and r["split"]=="test" and name!="teacher_recurrent")
                for name,z in candidates.items()}
        table[r["id"]]=dict(split=r["split"],kind=r["kind"],n=n,models=scores)
        print(count,r["id"],{k:round(z["CSI_global"],5) for k,z in scores.items()},flush=True)
    return table


def ranks(a,b):
    # Average tied ranks. Report a null value when every candidate ties.
    def mid(x):
        return np.array([(x<q-1e-6).sum()+.5*(abs(x-q)<=1e-6).sum() for q in x])
    x,y=mid(np.asarray(a)),mid(np.asarray(b))
    s=None if np.ptp(x)==0 or np.ptp(y)==0 else float(np.corrcoef(x,y)[0,1])
    idx=np.triu_indices(len(x),1)
    z1,z2=np.sign(x[:,None]-x)[idx],np.sign(y[:,None]-y)[idx]
    w=np.sqrt(np.sum(z1**2)*np.sum(z2**2))
    return s,float(np.sum(z1*z2)/w) if w else None


def branch_study(out,d):
    a,b,e,h,c=load(out,12,d)
    meta=read(out/"paths/branches.json")
    source=out/"paths/branches.npz"
    assert digest(source)==meta["sha256"]
    base=SceneBase(out,d)
    label=read(out/"dataset/episode-15.json")
    with np.load(out/"dataset"/label["anchor"],allow_pickle=False) as aa:
        initial=InitialCIR(aa,base.frequency,d)
    with np.load(out/"dataset"/label["source"],allow_pickle=False) as pp:
        raw=torch.as_tensor(pp["H"][-4:],device=d)
    with np.load(source,allow_pickle=False) as f:
        endpoints=f["packets"].copy()
    freq=torch.as_tensor(base.frequency,device=d)
    results={}
    all_methods={"v4":b,"cir":b,"absolute":b,"recurrent":b,"hybrid":h,"experts":e}
    for query in endpoints:
        packet=torch.as_tensor(query,device=d)
        ph=base.geometry(packet,initial)
        for label,net in all_methods.items():
            pred=run_field(net,a,packet,*ph,freq,c["nominal"],method="recurrent" if label=="experts" else label,
                           initial=initial.H0)[-1]
            results.setdefault(label,[]).append(pred)
    native=rate(raw,raw).sum(-1)
    report={}
    for name,estimate in results.items():
        v=torch.stack(estimate)
        proxy=rate(v,v).sum(-1)
        actual=rate(raw,v).sum(-1)
        k=int(proxy.argmax())
        sp,kendall=ranks(proxy.tolist(),native.tolist())
        report[name]=dict(proxy=proxy.tolist(),native=native.tolist(),deployed=actual.tolist(),choice=k,
                          top2_contains_best=int(native.argmax()) in proxy.topk(2).indices.tolist(),
                          action_regret=float(native.max()-native[k]),beam_regret=float(native[k]-actual[k]),
                          overstatement=float(proxy[k]-actual[k]),spearman=sp,kendall_tau_b=kendall)
    return report


@torch.inference_mode()
def evaluate(out, skip_branch=False):
    root=out/"evaluation"
    root.mkdir(exist_ok=True)
    d=torch.device("cuda:0")
    rows=[r for r in read(out/"dataset/manifest.json")["episodes"] if r["split"]!="train"]
    for count in (4,8,12):
        path=root/f"episodes-{count}.json"
        if path.exists():
            continue
        s=perf_counter()
        selection=[x for x in rows if count==12 or x["split"]=="validation"]
        records=evaluate_field(count,out,d,selection)
        write_json(path,dict(data=records,seconds=perf_counter()-s,scope="Initial H0 only for causal runs; teacher diagnostic explicitly named.",
                            contiguous_sample_interval_s=.01))
    if not skip_branch and not (root/"branches.json").exists():
        write_json(root/"branches.json",dict(results=branch_study(out,d),states=4,branch_duration_s=.4,online_reset_once=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--skip-branch",action="store_true")
    a=p.parse_args()
    evaluate(a.out,a.skip_branch)
