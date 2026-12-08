"""Learn certified mode visibility and coherent dynamic fields without inverse labels."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from dcn2_fit import (Field, calibrate, data_group, dynamic_metrics, flat_features,
                      geometry, load_atlas)
from dcn3_mesh import Mesh, compose_coeff, modal_mesh
from dcn_fit import dump, loss_fn, metrics, precision_report, rate, sha, sq, summarize

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/"artifacts/neural_wireless_environment_v3"
KINDS=("box","local","mesh","v2","learn","high")


class DynamicField(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind in ("v2","local"):
            self.legacy=Field("visibility" if kind=="v2" else "local")
        if kind in ("learn","high"):
            self.head=nn.Sequential(nn.Linear(28,40),nn.SiLU(),nn.Linear(40,40),
                                    nn.SiLU(),nn.Linear(40,4))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self,atlas,state,packet,prior,physical=None):
        if self.kind in ("v2","local"):
            return self.legacy(atlas,state,packet,prior),None
        k,g,_,box,_,prior_valid=packet
        active=state["present"][:,None,None,None]
        kind=atlas.kind
        static=(kind==0)*prior["center"]
        mode=(kind==1)|((kind==2)&(self.kind=="high"))
        block,valid,_=physical if physical is not None else (box,prior_valid.bool(),None)
        estimate=prior["center"]
        if self.kind in ("mesh","box"):
            gate=~(active&block)
        else:
            f=flat_features(atlas,state,prior,packet)
            logits=self.head(torch.cat((f,block[...,None].float()),dim=-1))
            vis=torch.where(block,-4.5,4.5)+5.*logits[...,0].tanh()
            gate=torch.where(active,vis.sigmoid(),1)
            learned=torch.view_as_complex(logits[...,1:3].contiguous().tanh())
            estimate=estimate+prior["scale"]*learned
            # The high-order branch cannot express an unsupported complex ray.
            # Confidence attenuates admitted higher-order modes only.
            if self.kind=="high":
                confidence=torch.where(kind==2,(logits[...,3]-1.).sigmoid(),1.)
                estimate=estimate*confidence
        actor=estimate*active*mode*valid
        return compose_coeff(k,static,gate,actor),gate


def group_data(root,r,device):
    s,t,f=data_group(root,r,device)
    with np.load(root/r["file"],allow_pickle=False) as v:
        t["first_actor"]=torch.as_tensor(v["first_actor"],device=device)
    return s,t,f


def certified(root,meta,count,r,d):
    c=meta["variants"][str(count)][r["site"]]["certificates"][r["group"]]
    p=root/c["file"]
    assert sha(p)==c["sha256"]
    with np.load(p,allow_pickle=False) as h:
        return tuple(torch.as_tensor(h[k],device=d) for k in ("blocked","valid","surface"))


def prior_data(root,meta,count,device,with_cert=True):
    bank={r["group"]:r for r in meta["groups"]}
    tabs={}; priors={}; training=[]
    for site,record in meta["variants"][str(count)].items():
        rows=[]
        for member in record["groups"]:
            r=bank[member["group"]]
            assert r["fold"]=="train"
            s,t,f=group_data(root,r,device)
            if site not in tabs:
                tabs[site]=load_atlas(root,meta,site,count,f,device)
            p=root/member["modal"]
            assert sha(p)==member["sha256"]
            with np.load(p,allow_pickle=False) as h:
                modes=torch.as_tensor(h["modal"],device=device)
            row=dict(record=r,state=s,truth=t,geometry=geometry(tabs[site],s),modal=modes,
                     cert=certified(root,meta,count,r,device) if with_cert else None)
            rows.append(row)
        priors[site]=calibrate(rows,tabs[site])
        training.extend(rows)
    return tabs,priors,training


def objective(field,gate,target,atlas,certificate,kind):
    pred,actor,_=field
    h=target["H"]
    induced=h[4:]-h[:4]
    act=pred[4:]-pred[:4]
    energy=sq(induced).sum((1,2,3)).clamp_min(5e-7)
    total=loss_fn(pred,h,.30,True,5e-7)+.40*(sq(act-induced).sum((1,2,3))/energy).mean()
    true=target["actor_H"][4:] if kind in ("high","v2") else target["first_actor"][4:]
    n=sq(true).sum().clamp_min(2e-6)
    total=total+.08*sq(actor[4:]-true).sum()/n
    absent=sq(true).mean(-1)<1e-17
    total=total+.04*(sq(actor[4:]).sum(-1)*absent).sum()/n
    if gate is not None and kind in ("learn","high"):
        mask=atlas.occupied&(atlas.kind==0)
        geo=(~certificate[0][4:]).float()
        prob=gate[4:].clamp(1e-5,1.-1e-5)
        term=-(geo*prob.log()+(1.-geo)*torch.log1p(-prob))
        # Keep real mesh labels soft: the independently frozen ray may still
        # be absent because of static geometry or native search support.
        total=total+.025*(term*mask).sum()/(4*mask.sum().clamp_min(1))
    return total


def fit(root,out,count,kind,epochs,d):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    torch.manual_seed(45017)
    torch.cuda.reset_peak_memory_stats(d)
    tick=perf_counter()
    meta=json.loads((root/"manifest.json").read_text())
    atlases,priors,rows=prior_data(root,meta,count,d)
    model=DynamicField(kind).to(d)
    n=sum(x.numel() for x in model.parameters())
    history=[]
    if n:
        opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.005)
        for epoch in range(epochs):
            loss=[]
            t=perf_counter()
            for i in torch.randperm(len(rows), generator=torch.Generator().manual_seed(45017+epoch)).tolist():
                r=rows[i];site=r["record"]["site"];a=atlases[site]
                prediction,gate=model(a,r["state"],r["geometry"],priors[site],r["cert"])
                cost=objective(prediction,gate,r["truth"],a,r["cert"],kind)
                opt.zero_grad(set_to_none=True);cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                loss.append(float(cost.detach()))
            info=dict(epoch=epoch+1,loss=float(np.mean(loss)),wall_s=perf_counter()-t)
            history.append(info)
            if (epoch+1)%5==0:
                print(kind,count,info,flush=True)
    export_keys=("center","scale","reference","points","delay","csi_scale")
    if kind!="local":
        priors={k:{name:p[name] for name in export_keys} for k,p in priors.items()}
    spec=dict(kind=kind,count=count,epochs=len(history),model_parameters=n,native_fit_groups=[r["record"]["group"] for r in rows],
              dataset_sha256=sha(root/"manifest.json"),train_wall_s=perf_counter()-tick,
              hardware=precision_report(d),history=history,model_source=sha(Path(__file__)))
    spec["hardware"]["torch"]=str(spec["hardware"]["torch"])
    cp=out/"frozen.pt"
    torch.save(dict(spec=spec,weights=model.state_dict(),calibration=priors),cp)
    dump(out/"fit.json",dict(**spec,checkpoint_sha256=sha(cp)))


def read_checkpoint(loc,root,d):
    file=loc/"frozen.pt"; assert sha(file)==json.loads((loc/"fit.json").read_text())["checkpoint_sha256"]
    ck=torch.load(file,map_location=d,weights_only=True)
    assert sha(root/"manifest.json")==ck["spec"]["dataset_sha256"]
    m=DynamicField(ck["spec"]["kind"]).to(d)
    m.load_state_dict(ck["weights"])
    m.eval()
    return m,ck


@torch.inference_mode()
def evaluate(root,loc,mesh_path,d):
    m,ck=read_checkpoint(loc,root,d)
    meta=json.loads((root/"manifest.json").read_text())
    count=ck["spec"]["count"]
    tri=Mesh(mesh_path,d)
    result=[]
    for r in meta["groups"]:
        if r["site"] not in ck["calibration"]:
            continue
        if r["fold"]=="train" and r["group"] not in ck["spec"]["native_fit_groups"]:
            continue
        s,t,f=group_data(root,r,d)
        a=load_atlas(root,meta,r["site"],count,f,d)
        packet=geometry(a,s)
        mesh=modal_mesh(a,s,packet,tri)
        yes=certified(root,meta,count,r,d)
        mismatches=[int((u!=v).sum()) for u,v in zip(mesh,yes,strict=True)]
        active=a.occupied&(a.kind==0)
        actor=a.occupied&(a.kind>0)
        manual=dict(static_active=int(active.sum())*4,
                    static_box_mismatch=int(((packet[3][4:]^yes[0][4:])&active).sum()),
                    box_overblocked=int((packet[3][4:]&~yes[0][4:]&active).sum()),
                    box_underblocked=int((~packet[3][4:]&yes[0][4:]&active).sum()),
                    mesh_static_mismatch=int(((mesh[0][4:]^yes[0][4:])&active).sum()),
                    mesh_actor_support_mismatch=int(((mesh[1][4:]^yes[1][4:])&actor).sum()),
                    actor_potential=int(actor.sum())*4,actor_certified_admissible=int((yes[1][4:]&actor).sum()),
                    all_kernel_differences=mismatches)
        (h,b,base),gate=m(a,s,packet,ck["calibration"][r["site"]],
                          mesh if m.kind in ("mesh","learn","high") else None)
        estimates={}
        for has,sl in (("on",slice(4,None)),("off",slice(None,4))):
            entries=[dict(group=r["group"],arm=x) for x in ("control","micro","rotation","joint")]
            estimates[has]=metrics(h[sl],{k:v[sl] for k,v in t.items()},entries,5e-7,b[sl] if has=="on" else None)
            ideal=rate(t["H"][sl],t["H"][sl]).sum(-1)
            actual=rate(t["H"][sl],h[sl]).sum(-1)
            proxy=rate(h[sl],h[sl]).sum(-1);i=proxy.argmax()
            estimates[has]["action_raw"]=dict(native=ideal.tolist(),predicted=proxy.tolist(),deployed=actual.tolist(),
                chosen=int(i),oracle=int(ideal.argmax()),top2_hit=bool((proxy.topk(2).indices==ideal.argmax()).any()),
                chosen_beam_regret=float(ideal[i]-actual[i]),chosen_action_regret=float(ideal.max()-ideal[i]))
        support={}
        if gate is not None:
            pred=(ck["calibration"][r["site"]]["center"][...,0].abs()*packet[1][...,0].abs()>1e-11)&(gate[...,0]>.5)
            label=t["los"][4:];x=pred[4:]
            match=int((x&label).sum()); tot=int(x.sum()+label.sum())
            support=dict(F1=2*match/tot if tot else None,false_los=int((x&~label).sum()),recovery_los=int(match))
        result.append(dict(**r,estimates=estimates,environment=dynamic_metrics(h,b,base,t),
                           geometry=manual, support=support))
    dump(loc/"evaluation.json",dict(spec=ck["spec"],rows=result,
                                 checkpoint_sha256=sha(loc/"frozen.pt"),
                                 field_scores_by_fold={k:summarize([y["estimates"]["on"]["CSI_global"] for y in result if y["fold"]==k])
                                  for k in sorted({x["fold"] for x in result})}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("fit","eval"))
    p.add_argument("--data",type=Path,default=OUT/"dataset")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mesh",type=Path,default=OUT/"actor-bvh.npz")
    p.add_argument("--kind",choices=KINDS,default="learn")
    p.add_argument("--count",type=int,choices=(10,16,22),default=22)
    p.add_argument("--epochs",type=int,default=35)
    z=p.parse_args()
    dev=torch.device("cuda:0")
    torch.empty((),device=dev)
    if z.op=="fit":
        fit(z.data,z.out,z.count,z.kind,z.epochs,dev)
    else:
        evaluate(z.data,z.out,z.mesh,dev)
