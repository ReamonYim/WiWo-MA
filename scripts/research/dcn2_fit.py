"""Learn observable coherent fields on frozen pair groups with a bounded modal gauge."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from dcn_field import Atlas, POSE, box_blocked, compose
from dcn_fit import (dump, features, loss_fn, metrics, precision_report, rate, sha, sq,
                     summarize, sync, take)
from dcn_local_modal import stationary_coordinates

OUT=Path(__file__).resolve().parents[2]/"artifacts/neural_wireless_environment_v2"
KINDS=("closed","local","direct","additive","visibility","composed")


def flat_features(atlas, state, reference, geometry):
    _,gain,delay,blocked,coords,weights=geometry
    parts,parameters,clearance=coords
    rr=reference["points"]
    dr=(parts-rr).flatten(-2).clamp(-2.,2.)*12
    length=(delay-reference["delay"]).clamp(-2.,2.)
    so=state["tx_r"][:,None,:,None,:,0].expand(*length.shape,3)
    order=atlas.active.sum(-1).expand_as(length)[...,None]/3
    cosines=torch.cat((parameters.clamp(-1.,2.),order),-1)
    law=(atlas.material[...,0].log1p().clamp_max(9.)/9).expand(*length.shape,3)
    kind=nn.functional.one_hot(atlas.kind,3).expand(*length.shape,3)
    strength=(gain.abs()*1e4).clamp_max(10.)
    x=torch.cat((dr,so,cosines,law,kind,
                 length[...,None],strength[...,None],
                 weights[...,None],clearance[...,None],blocked[...,None]),-1)
    return x.float()


def geometry(atlas,state):
    gain,delay,_=atlas.operands(state,interaction=False)
    coords,t=stationary_coordinates(atlas,state)
    current=state["tx"][:,None,:,None]
    blocked=torch.zeros_like(delay,dtype=torch.bool)
    clearance=torch.full_like(delay,20.)

    def margin(a,b):
        pos=state["actor_c"][:,None,None,None]
        rot=state["actor_r"][:,None,None,None]
        v=b-a
        w=a-pos
        fraction=(-(w*v).sum(-1)/v.square().sum(-1).clamp_min(1.e-16)).clamp(0.,1.)
        closest=((w+fraction[...,None]*v)[...,None,:] @ rot)[...,0,:]
        return (closest.abs()-state["half"][:,None,None,None]).amax(-1).clamp(-4.,20.)

    for j in range(3):
        point=coords[...,j,:]
        active=atlas.active[...,j]
        blocked |= box_blocked(current,point,state)&active
        clearance=torch.minimum(clearance,torch.where(active,margin(current,point),20.))
        current=torch.where(active[...,None],point,current)
    target=state["rx"][:,:,None,None]
    blocked |= box_blocked(current,target,state)
    clearance=torch.minimum(clearance,margin(current,target))
    clearance=torch.where(state["present"][:,None,None,None],clearance,0.)
    # A direction with no finite ordered intersection cannot be a specular hit.
    # Only apply this constraint to Actor-reflecting modes; the frozen static
    # modes retain the V1 carrier convention.
    ray_valid=((~atlas.active) | ((t>=-.001)&(t<=1.001))).all(-1)
    actor_weight=(ray_valid | (atlas.kind==0)).to(torch.float32)
    k=(atlas.phase(delay)*gain[...,None]).to(torch.complex64)
    return k,gain.to(torch.complex64),delay,blocked,(coords,t,clearance),actor_weight


def portable_pose(arr,device):
    return {k:torch.as_tensor(arr[k],device=device) for k in POSE}


def data_group(root, record, device):
    path=root/record["file"]
    assert sha(path)==record["sha256"]
    with np.load(path,allow_pickle=False) as n:
        targets={k:torch.as_tensor(n[k],device=device) for k in ("H","actor_H","los","actor_mask")}
        return portable_pose(n,device),targets,n["offsets"].copy()


def load_atlas(root,meta,site,count,offsets,device):
    row=meta["variants"][str(count)].get(site)
    if row is None:
        with np.load(root/next(iter(meta["variants"][str(count)].values()))["atlas"]) as f:
            data={k:np.zeros_like(v) for k,v in f.items()}
        data["occupied"][...,0]=True
        data["material"][...,0]=1.
    else:
        file=root/row["atlas"]
        assert sha(file)==row["sha256"]
        with np.load(file) as f:
            data=dict(f)
    return Atlas(data,meta["carrier_hz"],offsets).to(device)


def calibrate(rows,atlas):
    g=torch.cat([r["geometry"][1] for r in rows])
    m=torch.cat([r["modal"] for r in rows])
    mask=torch.cat([r["state"]["present"] for r in rows])[:,None,None,None]
    s=torch.where(atlas.kind==0,~mask,mask)
    denom=(sq(g)*s).sum(0)
    center=(g.conj()*m*s).sum(0)/denom.clamp_min(1e-24)
    # Robust prior: a dark polarization channel never grants an unbounded ratio.
    center=center*torch.minimum(torch.ones_like(center.real),12/center.abs().clamp_min(1e-12))
    # Strong non-neural baseline uses train-only coefficients interpolated in endpoint space.
    ratios=(g.conj()*m)/sq(g).clamp_min(1e-24)
    ratios=ratios*torch.minimum(torch.ones_like(ratios.real),12/ratios.abs().clamp_min(1e-12))
    ratio=torch.where((g.abs()>3e-9)&s,ratios,center)
    # Only retained training modes are allowed to instantiate field.
    return dict(center=center,scale=(center.abs()+.18*ratio.abs().amax(0)).clamp_max(6.),
                ratios=ratio,reference=take(rows[0]["state"],slice(0,1)),
                points=torch.where((atlas.kind>0)[...,None,None], rows[0]["geometry"][4][0][4:5],
                                   rows[0]["geometry"][4][0][:1]),
                delay=torch.where(atlas.kind>0,rows[0]["geometry"][2][4:5],rows[0]["geometry"][2][:1]),
                trajectory={k:torch.cat([r["state"][k][:4] for r in rows]) for k in ("tx","rx","tx_r")},
                csi_scale=torch.cat([r["truth"]["H"] for r in rows]).abs().square().mean((0,3)).sqrt().clamp_min(4e-8))


class Field(nn.Module):
    def __init__(self,kind,width=48):
        super().__init__()
        self.kind=kind
        self.width=width
        if kind in ("visibility","composed","additive"):
            self.static=nn.Sequential(nn.Linear(27,width),nn.SiLU(),nn.Linear(width,width),
                                      nn.SiLU(),nn.Linear(width,2))
            nn.init.zeros_(self.static[-1].weight)
            nn.init.zeros_(self.static[-1].bias)
        if kind in ("visibility","composed"):
            self.gate=nn.Sequential(nn.Linear(27,width),nn.SiLU(),nn.Linear(width,3))
            nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
        if kind in ("direct","additive"):
            self.direct=nn.Sequential(nn.Linear(29,width*2),nn.SiLU(),nn.Linear(width*2,width*2),
                                      nn.SiLU(),nn.Linear(width*2,128))
            if kind=="additive":
                nn.init.zeros_(self.direct[-1].weight);nn.init.zeros_(self.direct[-1].bias)

    def forward(self,atlas,state,bundle,cal):
        k,g,delay,blocked,xyz,actor_valid=bundle
        ctr=cal["center"]
        actor=(atlas.kind>0)[None]
        active=state["present"][:,None,None,None]
        stat=~actor
        blocked=blocked & stat
        if self.kind in ("closed","local"):
            # V1 box proxy, analytically applied to each mode.
            base=ctr
            if self.kind=="local":
                old=cal["trajectory"]
                tx=(state["tx"][:,None]-old["tx"]).square().sum(-1)
                rx=(state["rx"][:,None]-old["rx"]).square().sum(-1)
                rot=(state["tx_r"][:,None]-old["tx_r"]).square().sum((-1,-2))
                w=(tx[:,:,None,:]+rx[:,:,:,None]+.025*rot[:,:,None,:]+2e-6).reciprocal().float()
                w=w/w.sum(1,keepdim=True)
                r=cal["ratios"].reshape(-1,8,*ctr.shape)[:,:4].flatten(0,1)
                base=torch.where(stat,(w[...,None]*r[None]).sum(1),ctr)
            cs=base*stat
            ma=base*actor*active
            return compose(k,cs*~blocked+ma),compose(k,ma),compose(k,cs)
        if self.kind in ("direct","additive"):
            f=features(state,cal["reference"],blocked=None,multiscale=False,has_actor=True)
            # Absolute local coordinate and Actor-relative pose. Inputs remain
            # the same available endpoint and environment attributes.
            direct=self.direct(f)
            direct=torch.view_as_complex(direct.reshape(*direct.shape[:-1],64,2).contiguous())
            direct=direct*cal["csi_scale"][...,None]
            if self.kind=="direct":
                return direct,torch.zeros_like(direct),direct
        x=flat_features(atlas,state,cal,bundle)
        s=self.static(torch.cat((x[...,:-2],torch.zeros_like(x[...,-2:])), -1))
        # Fix the demodulated coefficient gauge through bounded amplitude/phase
        # corrections around the train-only center. No label for an arbitrary
        # inverse coefficient vector is supplied during end-to-end refinement.
        ca=ctr*(1.+.38*s[...,0].tanh())*torch.polar(torch.ones_like(s[...,1]),.30*s[...,1].tanh())
        baseline=compose(k,ca*stat)
        if self.kind=="additive":
            return baseline+direct*active,torch.zeros_like(direct),baseline
        logits=self.gate(x)
        # Static attenuation cannot affect the no-Actor member. Box blocking
        # is a prior here, not a hard ground-truth support label.
        gate=torch.where(active,(5.-10.*blocked.float()+logits[...,0]).sigmoid(),1.)
        cw=torch.view_as_complex(logits[...,1:].contiguous().tanh())
        coeff_actor=(ctr+cal["scale"]*cw)*actor*active*actor_valid
        if self.kind=="visibility":
            coeff_actor=coeff_actor*(atlas.kind==1)
        return compose(k,ca*stat*gate+coeff_actor),compose(k,coeff_actor),baseline


def reference_loss(output,truth,weight_delta=True):
    pred,actor,background=output
    h=truth["H"]
    difference=(h[4:]-h[:4]); q=pred[4:]-pred[:4]
    denominator=sq(difference).sum((1,2,3)).clamp_min(5e-7)
    # Dynamic actor counterfactuals and mechanical counterfactuals occupy
    # separate paired objectives with clear energy floors.
    actor_pair=(sq(q-difference).sum((1,2,3))/denominator).mean()
    power=sq(h).mean(-1)
    leakage=(sq(pred).mean(-1)*(power<=power.amax((1,2),keepdim=True)*1e-5)).sum()/power.sum().clamp_min(1e-13)
    total=loss_fn(pred,h,.30 if weight_delta else 0.,True,5e-7)+.35*actor_pair+.06*leakage
    if actor.abs().max()>0:
        true=truth["actor_H"][4:]
        denom=sq(true).sum().clamp_min(5e-6)
        total=total+.08*sq(actor[4:]-true).sum()/denom
    return total


def get_rows(root,meta,count,device):
    sites={}
    tables={}
    keep={diag["group"]:diag for site in meta["variants"][str(count)].values() for diag in site["groups"]}
    for r in meta["groups"]:
        if r["group"] not in keep:
            continue
        site=r["site"]
        state,truth,frequency=data_group(root,r,device)
        if site not in tables:
            tables[site]=load_atlas(root,meta,site,count,frequency,device)
        spec=keep[r["group"]]
        file=root/spec["modal"]
        assert sha(file)==spec["sha256"]
        with np.load(file) as f:
            coeff=torch.as_tensor(f["modal"],device=device)
        sites.setdefault(site,[]).append(dict(state=state,truth=truth,record=r,geometry=geometry(tables[site],state),modal=coeff))
    cal={site:calibrate(s,tables[site]) for site,s in sites.items()}
    return tables,cal,[r for s in sites.values() for r in s]


def fit(root,out,count,kind,epochs,seed,device):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats(device)
    t=perf_counter()
    meta=json.loads((root/"manifest.json").read_text())
    tables,cal,rows=get_rows(root,meta,count,device)
    model=Field(kind).to(device)
    parameters=sum(p.numel() for p in model.parameters())
    history=[]
    if parameters:
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005)
        for ep in range(epochs):
            start=perf_counter()
            order=torch.randperm(len(rows),generator=torch.Generator().manual_seed(ep+seed)).tolist()
            losses=[]
            for j in order:
                r=rows[j]; site=r["record"]["site"]
                values=model(tables[site],r["state"],r["geometry"],cal[site])
                loss=reference_loss(values,r["truth"])
                losses.append(float(loss.detach()))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            sync(device)
            stat=dict(epoch=ep+1,loss=float(np.mean(losses)),wall_s=perf_counter()-start)
            history.append(stat)
            if (ep+1)%5==0:
                print(kind,count,stat,flush=True)
    summary=dict(kind=kind,count=count,epochs=len(history),seed=seed,parameters=parameters,
                 wall_s=perf_counter()-t,epochs_trace=history,resources=precision_report(device),
                 dataset=sha(root/"manifest.json"),model_sha=sha(Path(__file__)))
    summary["resources"]["torch"]=str(summary["resources"]["torch"])
    ck=out/"frozen.pt"
    torch.save(dict(spec=summary,weights=model.state_dict(),cal=cal),ck)
    summary["checkpoint_sha256"]=sha(ck)
    dump(out/"fit.json",summary)


def dynamic_metrics(h,actor,base,truth):
    true=truth["H"]; expected=true[4:]-true[:4]; predicted=h[4:]-h[:4]
    d=sq(expected).sum((1,2,3))
    dev=sq(expected-predicted).sum((1,2,3))
    native_actor=sq(truth["actor_H"][4:]).mean(-1)
    a=sq(actor[4:]).mean(-1)
    ref=truth["actor_mask"][4:]
    est=a>1e-18
    r=native_actor.sum().clamp_min(1e-30)
    static_change=expected-truth["actor_H"][4:]
    predicted_static=predicted-actor[4:]
    return dict(actor_delta_nmse=summarize(dev/d.clamp_min(1e-30)),actor_delta_abs=summarize(dev),
                static_modulation_nmse=float(sq(predicted_static-static_change).sum()/sq(static_change).sum().clamp_min(1e-30)),
                new_coherent_field_nmse=float(sq(actor[4:]-truth["actor_H"][4:]).sum()/(64*r)),
                actor_link_recall=float((est&ref).sum()/ref.sum().clamp_min(1)),
                actor_energy_recall=float((native_actor*est).sum()/r),
                false_actor_link_count=int((est&~ref).sum()),false_actor_energy=float((a*~ref).sum()),
                predicted_single_chain_unblocked_energy=float(sq(base[4:]-h[4:]+actor[4:]).sum()))


@torch.inference_mode()
def evaluate(root,location,device):
    meta=json.loads((root/"manifest.json").read_text())
    frozen=location/"frozen.pt"
    assert sha(frozen)==json.loads((location/"fit.json").read_text())["checkpoint_sha256"]
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck=torch.load(frozen,map_location=device,weights_only=True)
    spec=ck["spec"]
    assert spec["dataset"]==sha(root/"manifest.json")
    f=Field(spec["kind"]).to(device)
    f.load_state_dict(ck["weights"])
    results=[]
    for r in meta["groups"]:
        if r["fold"]=="train" and r["group"] not in {x["group"] for y in meta["variants"][str(spec["count"])].values() for x in y["groups"]}:
            continue
        state,truth,frequencies=data_group(root,r,device)
        atlas=load_atlas(root,meta,r["site"],spec["count"],frequencies,device)
        unseen=r["site"] not in ck["cal"]
        if unseen:
            # All methods use the same geometry-only LOS extrapolation, never
            # coefficients inferred from the sealed route's reference data.
            val,_,_,_=atlas.kernel(state)
            h=compose(val,torch.ones_like(atlas.kind)); actor=torch.zeros_like(h); base=h
        else:
            h,actor,base=f(atlas,state,geometry(atlas,state),ck["cal"][r["site"]])
        entries=[dict(group=r["group"],arm=a) for a in ("control","micro","rotation","joint")]
        estimates={}
        for has,s in (("off",slice(0,4)),("on",slice(4,8))):
            estimates[has]=metrics(h[s],{k:v[s] for k,v in truth.items()},entries,5e-7,actor[s] if has=="on" else None)
            ideal=rate(truth["H"][s],truth["H"][s]).sum(-1)
            predicted=rate(h[s],h[s]).sum(-1)
            deployed=rate(truth["H"][s],h[s]).sum(-1)
            i=predicted.argmax()
            estimates[has]["action_raw"]=dict(native=ideal.tolist(),predicted=predicted.tolist(),deployed=deployed.tolist(),
                           chosen=int(i),oracle=int(ideal.argmax()),top2_hit=bool((predicted.topk(2).indices==ideal.argmax()).any()),
                           chosen_beam_regret=float(ideal[i]-deployed[i]),
                           chosen_action_regret=float(ideal.max()-ideal[i]))
        dyn=dynamic_metrics(h,actor,base,truth)
        results.append(dict(**r,field_available=not unseen,estimates=estimates,environment=dyn))
    dump(location/"evaluation.json",dict(checkpoint_sha256=sha(frozen),spec=spec,rows=results))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("fit","evaluate"))
    p.add_argument("--data",type=Path,default=OUT/"dataset")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=KINDS,default="composed")
    p.add_argument("--count",type=int,choices=(4,7,10),default=10)
    p.add_argument("--seed",type=int,default=2042)
    p.add_argument("--epochs",type=int,default=40)
    a=p.parse_args()
    d=torch.device("cuda:0")
    torch.empty((),device=d)
    if a.op=="fit":
        fit(a.data,a.out,a.count,a.kind,a.epochs,a.seed,d)
    else:
        evaluate(a.data,a.out,d)


if __name__=="__main__":
    main()
