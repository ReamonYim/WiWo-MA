"""Query a state-consistent static and dynamic Full64 field with bounded coherent learning."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from dcn2_device import pose
from dcn4_city import digest, read, write_json
from dcn4_dictionary import subset
from dcn4_field import Field, interpolate
from ssnaes_evaluate import ranks, score
from ssnaes_model import run_field, sq
from ssnaes_physics import InitialCIR
from ssnaes_train import load as load_previous
from ssnaes_v2_common import OLD, OUT, V4
from ssnaes_v2_numeric import C, dense, precise_spectrum

BUDGET=32
SEED=9782
VARIANTS=(("mode","certified"),("mode","raw"),("link","raw"),("combined","joint"))


def geometry_packets(out,row):
    p=out/"packets"/f"{row['id']}.npy"
    proof=read(p.with_suffix(".json"))
    assert proof["sha256"]==digest(p) and proof["plan_sha256"]==row["sha256"]
    return np.load(p,allow_pickle=False)


class SceneField:
    """Retain V4 exact Actor and static geometry and use one common face budget."""

    def __init__(self, site, d, bank=None):
        self.field=Field(V4,site,d,False,budget=BUDGET)
        ck=torch.load(V4/"fit/field.pt",weights_only=True,map_location=d)
        self.field.scales=ck["scales"][site]["3"]
        if bank is not None:
            self.field.variants=subset({"faces":{"bank":{site:bank}}},"bank",site,BUDGET,self.field.reflector,d)

    @property
    def radio(self):
        r=self.field.reflector
        return r.carrier,r.offsets

    def geometry(self, packet):
        x=pose(packet)
        f=self.field
        los,refl=f.static.readout(x,exact_static=f.exact_static)
        if f.scales is not None:
            coord,values=f.scales
            refl=refl*interpolate(x["rx"],coord,values)[...,None]
        gain,length,cosa,okay=f.actor_operands(x)
        r=f.reflector
        laws=r.laws[f.variants[0]]
        tx,rx=x["tx"],x["rx"]
        centers=x["actor_c"]
        disp_tx=(tx-centers[:,None])@x["actor_r"]
        disp_rx=(rx-centers[:,None])@x["actor_r"]
        geom=(disp_tx[:,None,:,None,:]+disp_rx[:,:,None,None,:])/100.
        m=torch.stack((cosa,length.clamp_max(250.)/250.,gain.abs().mul(8e3).clamp_max(4.),
                       laws[...,0].clamp_min(1.).log().expand_as(cosa)/10.,
                       laws[...,1].clamp_min(0.).log1p().expand_as(cosa)/10.),-1)
        features=torch.cat((m,geom.expand(*m.shape[:-1],3)),dim=-1).float()
        direct_length=(tx[:,None]-rx[:,:,None]).norm(dim=-1)
        return los,refl,gain,length,features,okay,direct_length


class DynamicCoefficient(nn.Module):
    def __init__(self,arch):
        super().__init__()
        self.arch=arch
        if arch in ("mode","combined"):
            self.mode=nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,2))
            nn.init.zeros_(self.mode[-1].weight)
            nn.init.zeros_(self.mode[-1].bias)
        if arch in ("link","combined"):
            self.link=nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,2))
            nn.init.zeros_(self.link[-1].weight)
            nn.init.zeros_(self.link[-1].bias)

    def forward(self, data, carrier, frequency, *, fast=False):
        los,refl,gain,length,features,visible,direct=data
        g=gain
        if self.arch in ("mode","combined"):
            z=torch.view_as_complex(self.mode(features).tanh().contiguous())
            g=gain*(1.+.45*z)
        actor=synthesize(g,length,carrier,frequency,visible,fast)
        if self.arch in ("link","combined"):
            m=abs(gain)
            energy=m.sum(-1)
            w=m/energy[...,None].clamp_min(1e-20)
            predictor=(w[...,None]*features).sum(-2).to(torch.float32)
            coeff=torch.view_as_complex(self.link(predictor).tanh().contiguous())
            # Link interaction is bandlimited and tied to an admitted
            # Actor interaction. No output on uncertified candidate support.
            active=visible.any(-1)
            delay=torch.where(active,(w*length).sum(-1),direct)
            actor=actor+synthesize((.20*coeff*energy*active)[...,None],delay[...,None],
                                   carrier,frequency,active[...,None],fast)
        return los+refl+actor,actor


def synthesize(g,length,carrier,f,visible,fast):
    if fast:
        return precise_spectrum(g,length,carrier,f)
    indices=torch.nonzero(visible.flatten(),as_tuple=True)[0]
    terms=dense(g.flatten()[indices],length.flatten()[indices],carrier,f)
    result=torch.zeros((g.numel()//g.shape[-1],len(f)),device=g.device,dtype=torch.complex128)
    result=result.index_add(0,indices//g.shape[-1],terms)
    return result.reshape(*g.shape[:-1],len(f)).to(torch.complex64)


def physics(data,carrier,f,*,fast=False):
    l,r,g,d,_,valid,_=data
    actor=synthesize(g,d,carrier,f,valid,fast)
    return l+r+actor,actor


@torch.inference_mode()
def compile_bank(path, plan, device):
    final=path/"face-bank.json"
    if final.exists():
        return read(final)
    sums=Counter()
    stages=[]
    d=dict(read(V4/"actor-dictionary.json")["faces"]["expanded"])
    ref=SceneField("v3-00",device)
    for row in plan["trajectories"]:
        if row["split"]!="train":
            continue
        f=path/"plans"/f"{row['id']}.json"
        assert digest(f)==row["sha256"]
        positions=geometry_packets(path,row)
        points=[]
        for i in (0,6,13):
            rays,_=ref.field.reflector.exhaustive(pose(torch.as_tensor(positions[i:i+1],device=device)))
            for face,_,_,h,_ in rays.values():
                sums[int(face)]+=float((abs(h)**2).sum())
            points.append(dict(sample=i,found=len(rays)))
        stages.append(dict(trajectory=row["id"],frames=points))
        print("compile",row["id"],flush=True)
    global_bank=[k for k,_ in sums.most_common()]
    bank={k:list(dict.fromkeys([*global_bank[:20],*old]))[:BUDGET] for k,old in d.items()}
    out=dict(faces=bank,budget=BUDGET,training_geometry_only=stages,old_independent_prior=d,
             protocol="12 geometry-only training probes, fully enumerated local surfaces. Shared car body.")
    write_json(final,out)
    return out


def load_definition(out,site,device):
    bank=read(out/"face-bank.json")
    return SceneField(site,device,bank["faces"][site])


def load_choice(out,device,key=None):
    top=read(out/"fit/frozen.json")
    selected=top["selected"] if key is None else key
    if selected=="certified_physics":
        return None
    spec=top["models"][selected]
    weight=out/"fit"/f"{selected}.pt"
    assert digest(weight)==spec["sha256"]
    model=DynamicCoefficient(spec["arch"]).to(device)
    model.load_state_dict(torch.load(weight,map_location=device,weights_only=True))
    return model.eval()


@torch.no_grad()
def gather(out,row,bank,d):
    ident=row["id"]
    plan=out/"plans"/f"{ident}.json"
    assert digest(plan)==row["sha256"]
    cert=out/"certified"/f"{ident}.npz"
    assert digest(cert)==read(cert.with_suffix(".json"))["array_sha256"]
    pack=geometry_packets(out,row)
    new=SceneField(row["site"],d,bank["faces"][row["site"]])
    old=SceneField(row["site"],d)
    x=torch.as_tensor(pack,device=d)
    parts=[new.geometry(a) for a in x.split(2)]
    operating=tuple(torch.cat(a) for a in zip(*parts,strict=True))
    previous=[physics(old.geometry(a),*old.radio) for a in x.split(2)]
    v4=tuple(torch.cat(a) for a in zip(*previous,strict=True))
    with np.load(cert,allow_pickle=False) as z:
        truth,certified,mask,missing,raw_actor=[torch.as_tensor(z[k],device=d) for k in
                ("raw100","certified","certified_coverage","unresolved_links","raw_components")]
    # Supervise only the independently captured first-order subfield.
    # Paths flagged unresolved are neither treated as absent nor used as targets.
    coverage=mask[:,3] & ~missing[:,1]
    return operating,truth,certified,coverage,v4,new.radio,raw_actor[:,3]


def summed(x):
    return x.flatten(1).sum(-1)


def norm_loss(a,b,*,step=False):
    scale=5e-7 if step else 1e-10
    return (summed(sq(a-b))/summed(sq(b)).clamp_min(scale)).mean()


def loss(net,data,y,cert,coverage,env,protocol):
    p,actor=net(data,*env)
    masked=coverage[...,None]
    pair=masked[1:] & masked[:-1]
    certified=norm_loss(actor*masked,cert[:,3]*masked)+.3*norm_loss(
        (actor[1:]-actor[:-1])*pair,(cert[1:,3]-cert[:-1,3])*pair,step=True)
    if protocol=="certified":
        return certified
    raw=norm_loss(p,y)+.35*norm_loss(p[1:]-p[:-1],y[1:]-y[:-1],step=True)
    return raw if protocol=="raw" else raw+.25*certified


def actor_metrics(estimate,target,known):
    threshold=1.e-13
    power=sq(target).mean(-1)
    predicted_power=sq(estimate).mean(-1)
    alive=power>threshold
    guess=predicted_power>threshold
    eligible=known[1:] | known[:-1]
    def transition(mask, reference,gain):
        observed=mask & eligible
        measured=reference & eligible
        good=observed & measured
        return dict(count=int(observed.sum()),predicted=int(measured.sum()),
            F1=float(2*good.sum()/(observed.sum()+measured.sum()).clamp_min(1)),
            energy_recall=float((gain*good).sum()/(gain*observed).sum().clamp_min(1e-30)),
            coherent_change_error_energy=float(sq((estimate[1:]-estimate[:-1])-(target[1:]-target[:-1]))[observed].sum()))
    return dict(birth=transition(alive[1:]&~alive[:-1],guess[1:]&~guess[:-1],power[1:]),
                death=transition(alive[:-1]&~alive[1:],guess[:-1]&~guess[1:],power[:-1]),
                certified_covered_nmse=float(sq(estimate-target)[known].sum()/sq(target)[known].sum().clamp_min(1e-30)),
                energy_outside_observed_actor_support=float(predicted_power[~alive].sum()))


def compact_metrics(pred, reference, *, rzf=False):
    q=score(pred,reference,with_rzf=rzf)
    err=pred-reference
    z=sq(err)
    q["overall_max_abs"]=float(err.abs().max())
    q["amplitude_RMSE"]=float((pred.abs()-reference.abs()).square().mean().sqrt())
    q["UE_NMSE"]=(z.sum((0,2,3))/sq(reference).sum((0,2,3)).clamp_min(1e-30)).tolist()
    q["panel_NMSE"]=(z.unflatten(2,(16,4)).sum((0,1,3,4))/
                   sq(reference).unflatten(2,(16,4)).sum((0,1,3,4)).clamp_min(1e-30)).tolist()
    q["freq_NMSE"]=(z.sum((0,1,2))/sq(reference).sum((0,1,2)).clamp_min(1e-30)).tolist()
    return q


def fit(out,epochs):
    p=out/"plan.json"
    manifest=read(p)
    gate=read(out/"certification-gate.json")
    assert gate["usable_certified_subfields"] and gate["plan_sha256"]==digest(p)
    home=out/"fit"
    home.mkdir(exist_ok=True)
    if (home/"frozen.json").exists():
        return
    d=torch.device("cuda:0")
    bank=compile_bank(out,manifest,d)
    subjects=[r for r in manifest["trajectories"] if r["kind"]=="event" and r["split"] in ("train","validation")]
    prepared=[(r,gather(out,r,bank,d)) for r in subjects]
    train=[(r,x) for r,x in prepared if r["split"]=="train"]
    validation=[(r,x) for r,x in prepared if r["split"]=="validation"]
    curves={}
    models={}
    with torch.no_grad():
        base_val=[]
        for _,x in validation:
            h=physics(x[0],*x[5])[0]
            y=x[1]
            base_val.append(float(norm_loss(h,y)+.35*norm_loss(h[1:]-h[:-1],y[1:]-y[:-1],step=True)))
    selected="certified_physics"
    best=sum(base_val)/len(base_val)
    for size in (2,4):
        for arch,target in VARIANTS:
            tag=f"{arch}-{target}-{size}"
            ck=home/f"{tag}.pt"
            entry_path=ck.with_suffix(".json")
            if entry_path.exists():
                entry=read(entry_path)
                assert entry["sha256"]==digest(ck) and entry["epochs"]==epochs
                models[tag]=entry
                curves[tag]=entry["validation_score"]
                if size==4 and curves[tag]<best:
                    best,selected=curves[tag],tag
                continue
            torch.manual_seed(SEED)
            torch.cuda.reset_peak_memory_stats()
            main=DynamicCoefficient(arch).to(d)
            optimizer=torch.optim.AdamW(main.parameters(),lr=.01)
            track=[]
            seconds=perf_counter()
            for i in range(epochs):
                main.train()
                batch=[]
                for r, (q,y,c,mask,_,radio,_) in train[:size]:
                    optimizer.zero_grad(set_to_none=True)
                    v=loss(main,q,y,c,mask,radio,target)
                    assert torch.isfinite(v), (tag,r["id"],i)
                    v.backward()
                    torch.nn.utils.clip_grad_norm_(main.parameters(),1.)
                    optimizer.step()
                    batch.append(v.item())
                track.append(float(np.mean(batch)))
            rows=[]
            with torch.no_grad():
                for r, (q,y,c,mask,_,radio,_) in validation:
                    h,a=main(q,*radio)
                    rows.append(dict(id=r["id"],raw_CSI=float(norm_loss(h,y)),raw_delta=float(norm_loss(
                        h[1:]-h[:-1],y[1:]-y[:-1],step=True)),actor=actor_metrics(a,c[:,3],mask)))
            tmp=ck.with_suffix(".tmp")
            torch.save(main.state_dict(),tmp)
            tmp.replace(ck)
            entry=dict(arch=arch,supervision=target,sha256=digest(ck),validation=rows,epochs=epochs,train_loss=track,
                       parameters=sum(p.numel() for p in main.parameters()),training=[r["id"] for r,_ in train[:size]],
                       seconds=perf_counter()-seconds,max_GPU_memory_bytes=torch.cuda.max_memory_allocated())
            curves[tag]=float(np.mean([q["raw_CSI"]+.35*q["raw_delta"] for q in rows]))
            entry["validation_score"]=curves[tag]
            models[tag]=entry
            write_json(entry_path,entry)
            if size==4 and curves[tag]<best:
                best=curves[tag]
                selected=tag
            print("fit",tag,round(curves[tag],6),flush=True)
    write_json(home/"frozen.json",dict(plan_sha256=digest(p),bank_sha256=digest(out/"face-bank.json"),
           models=models,selected=selected,validation_baseline=base_val,learning_curve=curves,seed=SEED,
           device=torch.cuda.get_device_name(d),selection="Lowest whole-validation CSI loss plus 0.35 times floored delta loss, baseline eligible."))


def previous_field(out,row,base,radio,device,nets):
    p=out/"packets"/f"{row['id']}-anchor.npz"
    proof=read(p.with_name(f"{row['id']}.json"))
    assert digest(p)==proof["anchor_sha256"]
    with np.load(p,allow_pickle=False) as raw:
        init=InitialCIR(raw,radio[1].cpu().numpy(),device)
    packet=torch.as_tensor(geometry_packets(out,row),device=device)
    points=pose(packet)
    beam,dist=zip(*(init.query(pose(a)) for a in packet.split(2)),strict=True)
    ref=(points["tx"][:,None]-points["rx"][:,:,None]).norm(dim=-1)
    common=(packet,base,torch.cat(beam),torch.cat(dist),ref,radio[1])
    a,b,_,h,params=nets
    predictions={"V1_CIR":common[2]}
    for name,method,model in (("V1_A","absolute",b),("V1_B","recurrent",b),("V1_C","hybrid",h)):
        predictions[name]=run_field(model,a,*common,params["nominal"],method=method,initial=init.H0)
    return predictions


def action_scores(pred, reference):
    from dcn_fit import rate

    raw=rate(reference,reference).sum(-1).tolist()
    estimate=rate(pred,pred).sum(-1).tolist()
    deployed=rate(reference,pred).sum(-1).tolist()
    native=int(np.argmax(raw))
    chosen=int(np.argmax(estimate))
    spearman,kendall=ranks(estimate,raw)
    return dict(Spearman=spearman,Kendall=kendall,top1=native==chosen,
        top2=native in np.argsort(estimate)[-2:],native=raw,proxy=estimate,deployed=deployed,
        selection_regret=raw[native]-raw[chosen],beam_regret=raw[chosen]-deployed[chosen])


@torch.inference_mode()
def evaluate(out):
    target=out/"evaluation.json"
    if target.exists():
        return
    bank=read(out/"face-bank.json")
    settings=read(out/"fit/frozen.json")
    d=torch.device("cuda:0")
    models={k:load_choice(out,d,k) for k in settings["models"] if k.endswith("-4")}
    previous=load_previous(OLD,12,d)
    r={}
    plan=read(out/"plan.json")
    for row in plan["trajectories"]:
        if row["split"] not in ("validation","test"):
            continue
        q,y,c,known,v4,radio,raw_actor=gather(out,row,bank,d)
        methods={"V4":v4,"certified_physics":physics(q,*radio)}
        methods.update({k:v(q,*radio) for k,v in models.items()})
        full_mask=known
        result={}
        for k,(h,a) in methods.items():
            result[k]=dict(raw=compact_metrics(h,y,rzf=row["split"]=="test"),
                partial_certified=compact_metrics(h,c.sum(1)),
                actor_certified=actor_metrics(a,c[:,3],full_mask),
                raw_actor_nmse=float(sq(a-raw_actor).sum()/sq(raw_actor).sum().clamp_min(1e-30)))
        for k,h in previous_field(out,row,v4[0],radio,d,previous).items():
            result[k]=dict(raw=compact_metrics(h,y,rzf=row["split"]=="test"),
                           partial_certified=compact_metrics(h,c.sum(1)),
                           information="Frozen V1 weights and same site's V4 geometry, initial raw CIR once.")
        h,a=methods["certified_physics"]
        oracle_cert=h+(c[:,3]-a)*known[...,None]
        oracle_raw=h+raw_actor-a
        r[row["id"]]=dict(split=row["split"],models=result,oracle_diagnostics={
            "certified_covered_Actor1":dict(raw=compact_metrics(oracle_cert,y),
                                        partial_certified=compact_metrics(oracle_cert,c.sum(1))),
            "Raw100K_Actor1":dict(raw=compact_metrics(oracle_raw,y),
                               partial_certified=compact_metrics(oracle_raw,c.sum(1))),
            "scope":"Replaces the same state's predicted first-order Actor field with its label. Neither deployment nor selection."})
        print(row["id"],"evaluated",flush=True)
    micro={}
    frozen_model=load_choice(out,d)
    for row in plan["trajectories"]:
        if row["kind"]!="micro":
            continue
        q,y,c,_,v4,radio,_=gather(out,row,bank,d)
        pred=(physics(q,*radio) if frozen_model is None else frozen_model(q,*radio))[0]
        path=read(out/"plans"/f"{row['id']}.json")
        inds=[i for i,t in enumerate(path["frames"]) if t["role"].startswith("translation-lambda-")
              and not t["role"].endswith("inflight") or t["role"] in ("rotation","joint")]
        choices={}
        for k,v in (("Raw100K",y),("partial_certified",c.sum(1))):
            samples=[]
            for i in inds:
                diff=sq(v[i]-v[0]).sum()
                error=sq((pred[i]-pred[0])-(v[i]-v[0])).sum()
                samples.append(dict(role=path["frames"][i]["role"],shift_m=path["frames"][i]["max_tx_shift_m"],
                                    delta_energy=float(diff),error_energy=float(error),
                                    delta_NMSE=float(error/diff.clamp_min(1e-24))))
            choices[k]=dict(full=compact_metrics(pred,v),actions=samples,rank=action_scores(pred[inds],v[inds]))
        micro[row["id"]]=choices
    # Old test data are a frozen replay regression, excluded from selection.
    with np.load(OLD/"dataset/episode-15.npz",allow_pickle=False) as data:
        pkt=torch.as_tensor(data["packet"][:101],device=d)
        old_y=torch.as_tensor(data["H"][:101],device=d)
    basis=SceneField("v3-00",d,bank["faces"]["v3-00"])
    selected=load_choice(out,d)
    states=[]
    for q in pkt.split(2):
        active=basis.geometry(q)
        states.append((physics(active,*basis.radio) if selected is None else selected(active,*basis.radio,fast=True))[0])
    historical=compact_metrics(torch.cat(states),old_y,rzf=True)
    holdout=read(OLD/"evaluation/branches.json")["results"]["v4"]
    with np.load(OLD/"paths/branches.npz",allow_pickle=False) as source:
        pk=torch.as_tensor(source["packets"][:,-1],device=d)
    # State-only operator result equals an explicitly evolved episode terminal.
    # This historical rank regression compares the same benchmark raw beams.
    with np.load(OLD/"dataset/episode-15.npz",allow_pickle=False) as source:
        truth=torch.as_tensor(source["H"][-4:],device=d)
    from dcn_fit import rate
    tmp=basis.geometry(pk)
    pred=(physics(tmp,*basis.radio) if selected is None else selected(tmp,*basis.radio,fast=True))[0]
    score_proxy=rate(pred,pred).sum(-1).tolist()
    native=rate(truth,truth).sum(-1).tolist()
    deployed=rate(truth,pred).sum(-1).tolist()
    choice=int(np.argmax(score_proxy))
    sp,kt=ranks(score_proxy,native)
    write_json(target,dict(frozen_sha256=digest(out/"fit/frozen.json"),new_events=r,micro_diagnostics=micro,old_101_regression=historical,
            old_rank_regression=dict(native=native,deployed=deployed,proxy=score_proxy,
                Spearman=sp,Kendall=kt,top2=int(np.argmax(native)) in np.argsort(score_proxy)[-2:],
                regret=max(native)-native[choice],reference_V4_spearman=holdout["spearman"])))
    

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","evaluate"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--epochs",type=int,default=18)
    a=p.parse_args()
    fit(a.out,a.epochs) if a.mode=="fit" else evaluate(a.out)
