"""Train absolute, causal recurrent and hybrid Full64 episode operators."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn4_city import digest, read, write_json
from ssnaes_model import Absolute, Evolution, fit_loss, run_field
from ssnaes_physics import OUT


def episode(out, r, device, *, load_reference=True):
    directory=out/"dataset"
    phy=out/"physics"/f"{r['id']}.npz"
    audit=read(phy.with_suffix(".json"))
    assert r["initial_anchor_sha256"]==audit["anchor_sha256"] and digest(phy)==audit["sha256"]
    file=directory/r["source"]
    assert digest(file)==r["source_sha256"]
    with np.load(file,allow_pickle=False) as a,np.load(phy,allow_pickle=False) as b:
        pack, f = (torch.as_tensor(a[k],device=device) for k in ("packet","f"))
        frames = tuple(torch.as_tensor(b[k],device=device) for k in ("absolute","cir","selected_length","los_length"))
        truth = torch.as_tensor(a["H"],device=device) if load_reference else None
        return (pack,*frames,f),truth


def step_set(data, frames):
    a,y=data
    return (*[x[:frames] for x in a[:-1]],a[-1]),y[:frames]


def train(out, epochs, smoke=False):
    seed=6721
    d=torch.device("cuda:0")
    label = "fit-smoke" if smoke else "fit"
    root=out/label
    root.mkdir(exist_ok=True)
    manifest=read(out/"dataset/manifest.json")
    candidates=[r for r in manifest["episodes"] if r["split"]=="train"]
    if smoke:
        candidates=candidates[:2]
    eligible=[r for r in candidates if (out/"physics"/f"{r['id']}.json").exists()]
    if not smoke:
        assert len(candidates)==len(eligible)==12, "The entire frozen train split must be available"
    assert eligible
    recs = [(r,step_set(episode(out,r,d),r["steps"])) for r in eligible]
    nominal=recs[0][1][0][0][:1].clone()
    # Nest counts by whole episode. The ordering cycles through all action
    # families before adding repeated mechanical-only trajectories.
    sizes = [len(recs)] if smoke else [4,8,12]
    fits = []
    for size in sizes:
        directory=root/f"episodes-{size}"
        directory.mkdir(exist_ok=True)
        weights=directory/"weights.pt"
        receipt=directory/"fit.json"
        if receipt.exists():
            assert digest(weights)==read(receipt)["weights_sha256"]
            fits.append(read(receipt))
            continue
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        a=Absolute().to(d)
        r=Evolution().to(d)
        e=Evolution(experts=True).to(d)
        h=Evolution().to(d)
        opt={}
        hist={}
        actual=["absolute","recurrent"] if size!=len(recs) else ["absolute","recurrent","experts","hybrid"]
        for method,net in zip(("absolute","recurrent","experts","hybrid"),(a,r,e,h),strict=True):
            if method not in actual:
                continue
            opt[method]=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.0015)
            hist[method]=[]
            for epoch in range(epochs):
                begin=perf_counter()
                losses=[]
                order=torch.randperm(size,generator=torch.Generator().manual_seed(seed+epoch))
                for index in order.tolist():
                    info, (args, truth)=recs[index]
                    if method!="absolute":
                        actual_method="hybrid" if method=="hybrid" else "recurrent"
                        predicted=run_field(net,a,*args,nominal,method=actual_method,initial=truth[0])
                    else:
                        predicted=run_field(r,a,*args,nominal,method="absolute")
                    loss=fit_loss(predicted,truth)
                    if not torch.isfinite(loss):
                        raise ValueError((method,info["id"],epoch))
                    opt[method].zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt[method].step()
                    if method=="hybrid":
                        a.zero_grad(set_to_none=True)
                    losses.append(float(loss.detach()))
                hist[method].append(dict(epoch=epoch+1,loss=float(np.mean(losses)),seconds=perf_counter()-begin))
                print(size,method,epoch+1,round(hist[method][-1]["loss"],5),flush=True)
        ck=dict(nominal=nominal, a=a.state_dict(),r=r.state_dict(),e=e.state_dict(),h=h.state_dict(),
                episode_ids=[rec[0]["id"] for rec in recs[:size]],methods=actual)
        torch.save(ck,weights.with_suffix(".tmp"))
        weights.with_suffix(".tmp").replace(weights)
        report=dict(methods=actual,episodes=ck["episode_ids"],n_episodes=size,
                    n_frames=sum(x[0]["steps"] for x in recs[:size]),seed=seed,
                    full_wall_s=perf_counter()-start,loss=hist,weights_sha256=digest(weights),
                    model_params={k:sum(x.numel() for x in m.parameters()) for k,m in zip(
                        ("absolute","recurrent","experts","hybrid"),(a,r,e,h),strict=True)},
                    device=torch.cuda.get_device_name(d),torch_version=str(torch.__version__),
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
        write_json(receipt,report)
        fits.append(report)
    write_json(root/"index.json",dict(variants=fits,validation_not_used_to_fit=True,raw_label="fixed 100000 rays; no duplicate removal"))


def load(out, count, device, *, smoke=False):
    root=out/("fit-smoke" if smoke else "fit")/f"episodes-{count}"
    p=root/"weights.pt"
    assert digest(p)==read(root/"fit.json")["weights_sha256"]
    model=torch.load(p,weights_only=True,map_location=device)
    a=Absolute().to(device)
    a.load_state_dict(model["a"])
    r=Evolution().to(device)
    r.load_state_dict(model["r"])
    e=Evolution(experts=True).to(device)
    e.load_state_dict(model["e"])
    h=Evolution().to(device)
    h.load_state_dict(model["h"])
    return a.eval(),r.eval(),e.eval(),h.eval(),model


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    train(a.out,a.epochs,a.smoke)
