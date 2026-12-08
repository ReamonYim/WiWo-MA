"""Supervise real continuous stationary points before coherent Full64 readout."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from dcn_field import dot, compose
from dcn_fit import (OUT, calibrate, delta, dump, load, loss_fn, metrics, pack_physical,
                     precision_report, sha, sq, sync, take)


def stationary_coordinates(atlas, state):
    tx = state["tx"][:, None, :, None]
    rx = state["rx"][:, :, None, None]
    ar = state["actor_r"][:, None, None, None, None]
    ac = state["actor_c"][:, None, None, None, None]
    active = atlas.active[None]
    moving = atlas.moving[None]
    normal = torch.where(moving[..., None], (ar @ atlas.normal[None, ..., None])[..., 0], atlas.normal)
    off = atlas.offset + torch.where(moving, dot(normal, ac), 0.)
    images = [tx]
    for i in range(3):
        n = normal[..., i, :]
        reflected = images[-1] - 2 * (dot(images[-1], n)-off[..., i])[..., None]*n
        images.append(torch.where(active[..., i, None], reflected, images[-1]))
    end = rx
    positions = []
    distances = []
    for i in range(2, -1, -1):
        n = normal[..., i, :]
        vector = images[i+1] - end
        divisor = dot(vector, n)
        t = (off[..., i]-dot(end,n)) / torch.where(divisor.abs() < 1e-10, 1., divisor)
        point = end + t[..., None]*vector
        end = torch.where(active[..., i, None], point, end)
        positions.append(point)
        distances.append(t)
    points = torch.stack(positions[::-1], -2)
    joints = torch.stack(distances[::-1], -1)
    local = ((points-ac)[..., None, :] @ ar)[..., 0, :]
    points = torch.where(moving[..., None], local, points)
    return torch.where(active[..., None], points, 0.), torch.where(active, joints, 0.)


def context(atlas, state, reference, gain, length, blocked):
    positions, t = stationary_coordinates(atlas, state)
    a = (positions-reference["hit"]).flatten(-2).clamp(-100., 100.)
    length = (length-reference["length"]).clamp(-2., 2.)
    actor = state["actor_c"][:, None, None, None] - reference["actor"][:, None, None, None]
    actor = (actor/3.).expand(-1,*length.shape[1:],-1)
    order = atlas.active.sum(-1).expand_as(length)
    orientation = state["tx_r"][:, None, :, None, :, 0].expand(-1,40,-1,length.shape[-1],-1)
    return torch.cat((a*8, t.clamp(-2.,2.), (gain.abs()*1e4)[...,None], (length*12)[...,None],
                      blocked[...,None], order[...,None], actor, orientation),-1).float()


class SurfaceResponse(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, 48), nn.SiLU(), nn.Linear(48, 48),
                                 nn.SiLU(), nn.Linear(48, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return torch.view_as_complex(self.net(x).contiguous())


def fit(pack, out, device, epochs, seed):
    if out.exists():
        raise FileExistsError(out)
    started = perf_counter()
    torch.manual_seed(seed)
    atlas, state, obs, rows, manifest = load(pack,device,("train","validation"))
    n = sum(r["split"] == "train" for r in rows)
    train = take(state,slice(n))
    cal = calibrate(atlas,train,{k:v[:n] for k,v in obs.items()})
    wave, gain, lengths, blocked = pack_physical(atlas,state)
    ref = dict(hit=stationary_coordinates(atlas,take(state,slice(1)))[0], length=lengths[:1],
               actor=state["actor_c"][:1])
    x = context(atlas,state,ref,gain,lengths,blocked)
    net = SurfaceResponse(x.shape[-1]).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0015)
    natural = delta(obs["H"][:n].reshape(-1,4,40,64,64))
    floor = float(torch.quantile(sq(natural).sum((1,2,3)),.10).clamp_min(1e-15))
    center, scale = cal["center"], cal["modal_scale"]
    history = []
    best = float("inf")
    best_state = None
    for epoch in range(epochs):
        sync(device)
        mark=perf_counter()
        order = torch.randperm(n//4,generator=torch.Generator().manual_seed(seed+epoch)).tolist()
        loss_sum = 0.
        for j in order:
            s = slice(4*j,4*j+4)
            coeff = center + scale*net(x[s])
            pred = compose(wave[s],coeff)
            # Paths are supervised only via their coherent pre-carrier fields;
            # missing/multiple native contributions are preserved.
            truth = obs["modal"][s]
            field_supervision = sq(gain[s]*coeff-truth).sum() / sq(truth).sum().clamp_min(1e-20)
            loss = loss_fn(pred,obs["H"][s],.35,True,floor) + .30*field_supervision
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            loss_sum += float(loss.detach())
        with torch.no_grad():
            valid = compose(wave[n:],center + scale * net(x[n:]))
            score = float(loss_fn(valid,obs["H"][n:],.35,True,floor))
        if score < best:
            best = score
            best_state = {k:v.detach().clone() for k,v in net.state_dict().items()}
        sync(device)
        history.append(dict(epoch=epoch+1,training=loss_sum/len(order),validation=score,seconds=perf_counter()-mark))
    net.load_state_dict(best_state)
    out.mkdir()
    check = out/"checkpoint.pt"
    torch.save(dict(model=net.state_dict(),calibration=cal,stationary_reference=ref,features=x.shape[-1],
                    manifest_sha256=sha(pack/"manifest.json")),check)
    with torch.no_grad():
        coeff = center + scale*net(x)
        prediction = compose(wave,coeff)
        actors = None if manifest["cohort"] == "static" else compose(wave*(atlas.kind!=0)[...,None],coeff)
        results = {
            key:metrics(prediction[s],{k:v[s] for k,v in obs.items() if k!="modal"}, rows[s], floor,
                        None if actors is None else actors[s])
            for key,s in (("train",slice(0,n)),("validation",slice(n,None)))
        }
    dump(out/"results.json", dict(wall_s=perf_counter()-started,seed=seed,checkpoint_sha256=sha(check),
                                 parameters=sum(p.numel() for p in net.parameters()),
                                 resources=precision_report(device),history=history,measures=results))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--epochs",type=int,default=65)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    fit(a.pack,a.out,torch.device(a.device),a.epochs,a.seed)
