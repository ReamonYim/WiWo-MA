"""Train and evaluate independent conditional models on complete route groups."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from dcn2_device import pose
from dcn4_city import digest, read, write_json
from ssnaes_v2_field import (geometry_packets,
                           load_choice, load_definition, norm_loss, physics as previous_physics)
from ssnaes_v2_numeric import dense
from ssnaes_v3_common import OUT, V2
from ssnaes_v3_field import Evolution, bank, physical
from ssnaes_v3_mixed import Mixed

SEED=8704
WIDTHS=(12,32,80)
CHOICES=("physics-v2","recovery","mixed")


def net(in_dim,width,out_dim):
    m=nn.Sequential(nn.Linear(in_dim,width),nn.SiLU(),nn.Linear(width,width),
                    nn.SiLU(),nn.Linear(width,out_dim))
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m


def geometric_features(x):
    tx=x["tx"][:,None,:,:].expand(-1,40,-1,-1)
    rx=x["rx"][:,:,None,:].expand(-1,-1,64,-1)
    center=x["actor_c"][:,None,None,:]
    rot=x["actor_r"][:,None]
    u,v=((q-center)@rot/100. for q in (tx,rx))
    direction=x["tx_r"][:,None,:,0].expand_as(u)
    receive=x["rx_r"][:,:,None,0].expand_as(v)
    return torch.cat((u,v,direction,receive),-1).float(),(tx-rx).norm(dim=-1)


def proposal_features(x,r,ids):
    c=x["actor_c"][:,None,:]
    orient=x["actor_r"]
    u=(x["tx"].mean(1,keepdim=True)-c)@orient
    rx=(x["rx"]-c)@orient
    group=[u/100.,rx.mean(1,keepdim=True)/100.,rx.std(1,keepdim=True)/100.]
    shared=torch.cat(group,-1).expand(-1,len(ids),-1)
    face=torch.cat((r.triangles[ids].mean(1)/5.,r.normal[ids],r.laws[ids,:2].abs().log1p()/5.),-1)
    return torch.cat((shared,face[None].expand(len(shared),-1,-1)),-1).float()


class DynamicModel(nn.Module):
    def __init__(self,kind,width):
        super().__init__()
        self.kind=kind
        self.net=net(11 if kind=="coefficient" else 17 if kind=="proposal" else 12,width,1 if kind=="proposal" else 2)

    def forward(self,data,carrier,f):
        los,refl,first,mixed,coord,direct,pack=data
        if self.kind=="coefficient":
            frame,link,g,l,v=pack
            coeff=torch.view_as_complex(self.net(v).contiguous().tanh())
            wave=dense(g*(1.+.45*coeff),l,carrier,f)
            a=torch.zeros((len(los)*40*64,len(f)),device=los.device,dtype=torch.complex128)
            a=a.index_add(0,frame*40*64+link,wave).reshape_as(los).to(torch.complex64)
            return los+refl+a+mixed,a
        if self.kind=="proposal":
            raise TypeError("Proposal model must be independently validated before field synthesis")
        z=torch.view_as_complex(self.net(coord).tanh().contiguous())*.0002
        if self.kind=="dynamic":
            # A neural dynamic-field control. No output where the local geometry
            # admitted neither an Actor mode nor a mixed path.
            z=z*((first.abs().amax(-1)>0)|(mixed.abs().amax(-1)>0))
        field=dense(z,direct,carrier,f).to(torch.complex64)
        if self.kind=="dynamic":
            return los+refl+field,field
        return field,field


def proof(out,row):
    c=out/"closure"/f"{row['id']}.npz"
    assert digest(c)==read(c.with_suffix(".json"))["arrays_sha256"]
    p=out/"certified"/f"{row['id']}.npz"
    assert digest(p)==read(p.with_suffix(".json"))["array_sha256"]
    return p,c


@torch.inference_mode()
def experiment(out,row,device,*,old=False):
    p,c=proof(out,row)
    q=torch.as_tensor(geometry_packets(out,row),device=device)
    field=Evolution(out,row["site"],device)
    mixed=Mixed(out,device,field.reflector)
    g1=[]
    baseline=[]
    vals=[]
    source=load_definition(V2,row["site"],device) if old else None
    saved=load_choice(V2,device,"mode-certified-4") if old else None
    for frame,a in enumerate(q.split(1)):
        x=pose(a)
        d=field.operands(a)
        h,actor,los,refl=physical(d,*field.radio,fast=True)
        z=mixed.readout(x)
        coord,direct=geometric_features(x)
        _,u,t,k=torch.nonzero(d[-1],as_tuple=True)
        vals.append((los,refl,actor,z,coord,direct))
        g1.append((torch.full_like(u,frame),u*64+t,d[2][0,u,t,k],
                  d[3][0,u,t,k],d[4][0,u,t,k]))
        if old:
            d0=source.geometry(a)
            previous=previous_physics(d0,*source.radio,fast=True)
            frozen=saved(d0,*source.radio,fast=True)
            baseline.append((*previous,*frozen))
    data=tuple(torch.cat(v) for v in zip(*vals,strict=True))
    states=tuple(torch.cat(v) for v in zip(*g1,strict=True))
    with np.load(p,allow_pickle=False) as ref,np.load(c,allow_pickle=False) as certified:
        raw=torch.as_tensor(ref["raw100"],device=device)
        raw_actor=torch.as_tensor(ref["raw_components"][:,3],device=device)
        cert=torch.as_tensor(certified["fields"],device=device)
        exhaustive=torch.as_tensor(certified["full_actor_first"],device=device)
        nonempty=cert[:,3].abs().amax(-1)>0
        observed=(nonempty&~torch.as_tensor(ref["unresolved_links"][:,1],device=device))|exhaustive[:,None,None]
        complete=torch.as_tensor(ref["certified_coverage"],device=device).any(1)
        unknown=torch.as_tensor(ref["unresolved_links"],device=device).any(1)
        shared=complete&~unknown
        deltas=torch.as_tensor(certified["delta_components"],device=device)
    return (*data,states),raw,cert,observed,shared,q,field.radio,raw_actor,deltas,tuple(
            torch.cat(v) for v in zip(*baseline,strict=True)) if old else ()


def thaw(x):
    if isinstance(x,torch.Tensor):
        return x.clone()
    if isinstance(x,tuple):
        return tuple(thaw(v) for v in x)
    return x


def objective(model,data,raw,cert,covered,radio,mode):
    field,actor=model(data,*radio)
    a=norm_loss(field,raw)+.35*norm_loss(field.diff(dim=0),raw.diff(dim=0),step=True)
    if model.kind=="full" or mode=="raw":
        return a
    mask=covered[...,None]
    pair=mask[1:]&mask[:-1]
    target=cert[:,3]
    if model.kind=="dynamic":
        target=target+cert[:,4]
        mask=mask&(cert[:,4].abs().amax(-1,keepdim=True)>0)
        pair=mask[1:]&mask[:-1]
    b=norm_loss(actor*mask,target*mask)
    b=b+.35*norm_loss(actor.diff(dim=0)*pair,target.diff(dim=0)*pair,step=True)
    return b if mode=="certified" else a+.25*b


def baseline_score(h,raw):
    return norm_loss(h,raw)+.35*norm_loss(h.diff(dim=0),raw.diff(dim=0),step=True)


def proposals(out,rows,d):
    result=[]
    for row in rows:
        e=Evolution(out,row["site"],d)
        packet=geometry_packets(out,row)
        ids=e.table[0]
        indices=[]
        view=[]
        reward=[]
        for p in sorted((out/"all-actor"/row["id"]).glob("*.npz")):
            i=int(p.stem)
            indices.append(i)
            with np.load(p,allow_pickle=False) as z:
                q=np.zeros(len(ids))
                for j,face in enumerate(ids.tolist()):
                    q[j]=np.sum(np.abs(z["gain"][z["identity"][:,2]==face])**2)
                reward.append(q)
            x=pose(torch.as_tensor(packet[i:i+1],device=d))
            view.append(proposal_features(x,e.reflector,ids)[0])
        y=torch.as_tensor(np.asarray(reward),device=d,dtype=torch.float32)
        result.append((torch.stack(view),y/y.amax(-1,keepdim=True).clamp_min(1.e-20)))
    return result


def fit(out,epochs):
    base=out/"fit"
    if (base/"frozen.json").exists():
        return
    base.mkdir(exist_ok=True)
    plan=read(out/"plan.json")
    train=[r for r in plan["trajectories"] if r["split"]=="train"]
    val=[r for r in plan["trajectories"] if r["split"]=="validation"]
    scopes=(*train,*val)
    certified={}
    for r in scopes:
        case,closed=proof(out,r)
        receipt=read(closed.with_suffix(".json"))
        assert receipt["plan_sha256"]==r["sha256"]
        assert len(receipt["frames"])==r["frames"] and all(np.isclose(a["dt_s"],.01) for a in receipt["delta"])
        assert sum(frame["full_first"] for frame in receipt["frames"])==5
        certified[r["id"]]=dict(native_union_sha256=digest(case),
              closure_sha256=digest(closed),independent_actor_frames=5)
    write_json(out/"certification-gate.json",dict(eligible_splits=["train","validation"],
        artifacts=certified,plan_sha256=digest(out/"plan.json"),
        supported_scope="Strict 10 ms continuous pairs; full-mesh Actor supervisions only on enumerated states and otherwise limited to independently resolved support. Raw and unresolved components preserved."))
    bank(out)
    d=torch.device("cuda:0")
    prepared={r["id"]:thaw(experiment(out,r,d)) for r in scopes}
    prop=proposals(out,scopes,d)
    models={}
    scores={}
    for m in CHOICES:
        losses=[]
        for row in val:
            data,raw,*_=prepared[row["id"]]
            los,refl,first,higher,*_=data
            if m=="physics-v2":
                engine=load_definition(V2,row["site"],d)
                queries=prepared[row["id"]][5]
                with torch.inference_mode():
                    h=torch.cat([previous_physics(engine.geometry(x),*engine.radio,fast=True)[0] for x in queries.split(1)])
            else:
                h=los+refl+first+(higher if m=="mixed" else 0)
            losses.append(float(baseline_score(h,raw)))
        scores[m]=float(np.mean(losses))
    jobs=[("coefficient",w,"joint",4) for w in WIDTHS]+[
          ("coefficient",32,"raw",4),("coefficient",32,"certified",4),
          ("coefficient",32,"joint",2),("proposal",32,"certified",4),
          ("dynamic",32,"joint",4),("full",32,"raw",4)]
    for kind,width,mode,n in jobs:
        tag=f"{kind}-{width}-{mode}-{n}"
        dst=base/f"{tag}.pt"
        receipt=dst.with_suffix(".json")
        if receipt.exists():
            past=read(receipt)
            assert digest(dst)==past["sha256"] and epochs==past["epochs"]
            models[tag]=past
            if kind not in ("proposal","full") and n==4:
                scores[tag]=past["validation_score"]
            continue
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(SEED)
        model=DynamicModel(kind,width).to(d)
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        history=[]
        mark=perf_counter()
        for _ in range(epochs):
            loss=[]
            for j,row in enumerate(train[:n]):
                opt.zero_grad(set_to_none=True)
                data,y,c,mask,_,_,radio,*_=prepared[row["id"]]
                if kind=="proposal":
                    x,p=prop[j]
                    v=(torch.nn.functional.binary_cross_entropy_with_logits(model.net(x)[...,0],p,reduction="none")*(1+20*p)).mean()
                else:
                    v=objective(model,data,y,c,mask,radio,mode)
                assert torch.isfinite(v)
                v.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                loss.append(float(v.detach()))
            history.append(float(np.mean(loss)))
        with torch.no_grad():
            values=[]
            for j,r in enumerate(val):
                x,y,_,_,_,_,radio,*_=prepared[r["id"]]
                if kind=="proposal":
                    a,p=prop[j+len(train)]
                    ii=model.net(a)[...,0].topk(min(32,a.shape[1]),dim=-1).indices
                    values.append(float((p.gather(1,ii).sum(dim=1)/p.sum(dim=1).clamp_min(1.e-15)).mean()))
                else:
                    h,_=model(x,*radio)
                    values.append(float(baseline_score(h,y)))
        torch.cuda.synchronize()
        tmp=dst.with_suffix(".tmp")
        torch.save(model.state_dict(),tmp)
        tmp.replace(dst)
        row=dict(kind=kind,width=width,mode=mode,n_train_episodes=n,epochs=epochs,parameters=sum(p.numel() for p in model.parameters()),
                 training_loss=history,validation_rows=values,validation_score=float(np.mean(values)),
                 seconds=perf_counter()-mark,peak_cuda_bytes=torch.cuda.max_memory_allocated(),sha256=digest(dst))
        write_json(receipt,row)
        models[tag]=row
        if kind not in ("proposal","full") and n==4:
            scores[tag]=row["validation_score"]
        print(tag,values,flush=True)
    selected=min(scores,key=scores.get)
    write_json(base/"frozen.json",dict(selected=selected,scores=scores,models=models,epochs=epochs,seed=SEED,
        train=[x["id"] for x in train],validation=[x["id"] for x in val],device=torch.cuda.get_device_name(d),
        plan_sha256=digest(out/"plan.json"),face_sha256=digest(out/"face-bank.json"),
        mixed_sha256=digest(out/"mixed-bank.json"),training_certificate={r["id"]:digest(out/"closure"/f"{r['id']}.json") for r in scopes},
        selection="Lowest full-channel CSI plus 0.35 normalized delta score on complete validation route. Equal baseline eligibility."))
    print("frozen",selected,scores,flush=True)


def load_model(out,name,d):
    spec=read(out/"fit/frozen.json")["models"][name]
    weight=out/"fit"/f"{name}.pt"
    assert digest(weight)==spec["sha256"]
    model=DynamicModel(spec["kind"],spec["width"]).to(d)
    model.load_state_dict(torch.load(weight,weights_only=True,map_location=d))
    return model.eval()


def propose(engine,x,model,budget):
    from ssnaes_v2_field import synthesize
    r=engine.reflector
    ids,groups,n=engine.table
    logits=model.net(proposal_features(x,r,ids))[0,:,0]
    choose=logits.argsort(descending=True,stable=True)[:budget]
    gain,length,_,valid=r.dense(x,ids[choose],groups[choose],n)
    return synthesize(gain,length,r.carrier,r.offsets,valid,True)


def looked_up(engine,x,reference,budget):
    r=engine.reflector
    ids,groups,n=engine.table
    picked=ids[:budget]
    gain,_,_,visibility=r.dense(x,picked,groups[:budget],n)
    index=torch.nonzero(visibility[0],as_tuple=False).cpu().numpy()
    planes=r.plane[picked].cpu().numpy()
    found={(u,t,planes[i]) for u,t,i in index}
    g=reference["gain"]
    field=dense(torch.as_tensor(g,device=r.offsets.device),torch.as_tensor(reference["length"],device=r.offsets.device),
                r.carrier,r.offsets)
    identity=reference["identity"]
    targets={(u,t,p) for u,t,_,p in identity}
    present=np.array([(u,t,p) in found for u,t,_,p in identity],dtype=bool)
    omitted=torch.zeros((40,64,64),device=r.offsets.device,dtype=torch.complex128)
    for (u,t,_,_),f,hit in zip(identity,field,present,strict=True):
        if not hit:
            omitted[u,t]+=f
    return dict(target=len(targets),selected=len(found),recall=int(present.sum()),
        total_modal_energy=float(np.sum(abs(g)**2)),recovered_modal_energy=float(np.sum(abs(g[present])**2)),
        missed_coherent_energy=float(omitted.abs().square().sum()),uncorroborated_mode_count=len(found-targets),
        uncorroborated_modal_energy=float(sum(abs(gain[0,u,t,i]).square() for u,t,i in index if (u,t,planes[i]) not in targets)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","evaluate"))
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--epochs",type=int,default=18)
    a=parser.parse_args()
    if a.mode=="fit":
        fit(a.out,a.epochs)
    else:
        from ssnaes_v3_evaluate import evaluate, historical
        evaluate(a.out)
        historical(a.out)


if __name__=="__main__":
    main()
