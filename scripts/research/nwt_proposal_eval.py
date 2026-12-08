"""Independent native fold evaluation at identical per-link proposal budgets."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_native_results import evaluate_actions
from nwt_proposal import Memory, key, native_groups
from wiwo_ma.neural_sim.model import Network
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v2.train import percentiles
from wiwo_ma.platform.config import ROOT


def direct_features(state):
    tx=np.asarray(state["tx_port_positions"],float)
    rx=np.asarray(state["rx_port_positions"],float)
    displacement=rx[:,None]-tx
    shape=displacement.shape
    tx_angle=np.asarray(state["tx_port_orientations_rad"])
    rx_angle=np.asarray(state["rx_port_orientations_rad"])
    actor=np.asarray(state["actors"][0]["position_m"]) if state["actors"] else np.zeros(3)
    d=np.linalg.norm(displacement,axis=-1)
    geometry=np.concatenate((displacement/20,
        np.broadcast_to(tx[None]/50,shape),np.broadcast_to(rx[:,None]/50,shape),
        np.broadcast_to(tx_angle[None],shape),np.broadcast_to(rx_angle[:,None],shape),
        (actor-(rx[:,None]+tx)*.5)/15,d[...,None]/40),axis=-1)
    wavelengths=np.array([.11,.17,.34,1.0,3.0,10.])
    phases=2*np.pi*d[...,None]/wavelengths
    return np.concatenate((geometry,np.cos(phases),np.sin(phases)),axis=-1)


def train_direct(train,validation,width,seed,epochs):
    sets=[]
    for groups in (train,validation):
        pool=[]
        for states in groups.values():
            for _,state,h,_,_,_ in states.values():
                x=direct_features(state)
                y=h[:,0]
                pool.append((x.reshape(-1,x.shape[-1]),y.reshape(-1,y.shape[-1])))
        sets.append(pool)
    prepared,validation=sets
    measure=np.sqrt(np.mean([np.mean(abs(h)**2) for _,h in prepared]))
    if not np.isfinite(measure) or measure==0:
        raise ValueError("Training set has no complex power")
    d=prepared[0][0].shape[-1]
    f=prepared[0][1].shape[-1]
    model=Network([d,width,width,2*f],seed)
    rng=np.random.default_rng(seed)
    best=None
    start=perf_counter()
    for _ in range(epochs):
        for i in rng.permutation(len(prepared)):
            x,y=prepared[i]
            target=np.concatenate((y.real,y.imag),axis=-1)/measure
            p,history=model.forward(x)
            error=(p-target)/len(p)
            model.update(history,error,1e-3)
        losses=[]
        for x,y in validation:
            p,_=model.forward(x)
            actual=(p[:,:f]+1j*p[:,f:])*measure
            losses.append(np.sum(abs(actual-y)**2)/max(np.sum(abs(y)**2),1e-30))
        value=float(np.median(losses))
        if best is None or value<best[0]:
            best=(value,[p.copy() for p in model.parameters])
    for a,b in zip(model.parameters,best[1],strict=True):
        a[:]=b
    def forward(state,shape):
        x=direct_features(state)
        raw=model.forward(x.reshape(-1,x.shape[-1]))[0]
        return ((raw[:,:f]+1j*raw[:,f:])*measure).reshape(shape)
    return forward,dict(parameters=sum(x.size for x in model.parameters),measured_wall_s=perf_counter()-start,
                        validation_median_CSI_nmse=best[0],training_groups=len(train))


def evaluate(args):
    train,plan=native_groups(args.train,"train")
    val,val_plan=native_groups(args.validation,"validation")
    ledger=json.loads((args.proposal/"receipt.json").read_text())
    if val_plan!=plan or plan!=ledger["split_plan_sha256"] or sorted(train)!=ledger["train_group_ids"]:
        raise ValueError("Compare only the proposal's fixed training anchors and split")
    # Train the competitive direct baseline and load the frozen proposal before
    # the independent test fold is opened or searched.
    direct,cost=train_direct(train,val,ledger["width"],ledger["seed"],args.direct_epochs)
    with np.load(args.proposal/"proposal.npz",allow_pickle=False) as params:
        norm,scale=params["mean"],params["scale"]
        net=Network([len(norm),ledger["width"],ledger["width"],1],ledger["seed"])
        for i,item in enumerate(net.parameters):
            item[:]=params[f"param{i}"]
    ranker=lambda x:net.forward((x-norm)/scale)[0][:,0]
    memory=Memory({g:rows["control"] for g,rows in train.items()},Vehicle(args.assets/"vehicle-receipt.json"))
    test,test_plan=native_groups(args.test,"test")
    if test_plan!=plan or set(train)&set(test) or set(val)&set(test):
        raise ValueError("Test must be the independent fold of the same plan")
    results=dict(distinct_test_groups=len(test),direct_fit=cost,train_plan_sha256=plan,
                 memory_initialization_s=memory.initialization_s,results={},scope="Reference original native CFR, serial physical query CPU")
    for model,mode,policy,k in (
            ("single","single","finite",None),("nearest2","nearest","finite",None),
            ("union","union","finite",None),("direct",None,None,None),
            *[(f"{method}_{k}","union","finite",k) for k in (4,8,16) for method in ("deterministic","proposal")]):
        raw={}
        for group,rows in test.items():
            timings={}
            pred={}
            for tag,(_,state,h,_,rays,_) in rows.items():
                start=perf_counter()
                if model=="direct":
                    value=direct(state,h.shape)
                    timing=dict(total_s=perf_counter()-start)
                else:
                    value,timing=memory.query(state,mode,policy=policy,budget=k,
                            ranker=ranker if model.startswith("proposal") else None)
                    if rays:
                        truth={str(key(ray)) for ray in rays}
                        allowed=set(timing.pop("allowed_support_keys"))
                        timing["native_raw_family_recall"]=len(truth&allowed)/len(truth)
                pred[tag]=value
                timings[tag]=timing
            row=evaluate_actions({tag:r[2] for tag,r in rows.items()},pred,args.noise_floor)
            row["query_components"]=timings
            raw[group]=row
        report=dict(by_group=raw,CSI_nmse=percentiles([x["nmse"] for v in raw.values() for x in v["actions"].values()]),
             delta_nmse=percentiles([x["delta_nmse"] for v in raw.values() for x in v["actions"].values()
                                         if x["delta_nmse"] is not None]),
             decisions_regret=percentiles([r["regret_bits_per_s_Hz"] for r in raw.values()]),
             channel_query_s=percentiles([x["total_s"] for v in raw.values() for x in v["query_components"].values()]))
        results["results"][model]=report
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for kind in ("train","validation","test"):
        p.add_argument("--"+kind,nargs="+",type=Path,required=True)
    p.add_argument("--proposal",type=Path,required=True)
    p.add_argument("--assets",type=Path,default=ROOT/"artifacts/neural_sim_v3/town-assets")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--direct-epochs",type=int,default=12)
    p.add_argument("--noise-floor",type=float,required=True)
    a=p.parse_args()
    if a.direct_epochs<=0 or a.noise_floor<0:
        p.error("Use positive epochs and a measured nonnegative relative repeat-noise floor")
    outcome=evaluate(a)
    with a.out.open("x") as f:
        json.dump(outcome,f,indent=2,allow_nan=False)
        f.write("\n")
