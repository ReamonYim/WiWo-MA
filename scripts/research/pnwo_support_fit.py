"""L40 training and synchronized scoring of geometry-generated path proposals."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn


class ChainScore(nn.Module):
    def __init__(self, method, width=32):
        super().__init__()
        self.method = method
        self.encoder = nn.Sequential(
            nn.Linear(54 + 9 * (method == "physical"), width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.output = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1)
        )

    def forward(self, raw, physics, user):
        nodes = self.encoder(
            torch.cat((raw, physics), -1) if self.method == "physical" else raw
        )
        # Candidate chains incident to the same RX share a learned graph
        # summary, but individual ray geometry is retained by the readout.
        summary = nodes.new_zeros((40, nodes.shape[-1]))
        summary.index_add_(0, user, nodes)
        count = nodes.new_zeros(40)
        count.index_add_(0, user, torch.ones_like(user, dtype=nodes.dtype))
        summary = summary / count.clamp_min(1.0)[:, None]
        return self.output(torch.cat((nodes, summary[user]), -1))[:, 0]


def load(root):
    out = {}
    for p in sorted(root.glob("*.npz")):
        with np.load(p, allow_pickle=False) as x:
            out[p.stem] = tuple(
                torch.from_numpy(x[k]).cuda()
                for k in ("x", "physics", "users", "energy")
            )
    if not out:
        raise ValueError(f"Empty candidate pack: {root}")
    return out


def objective(estimate, z):
    y = (z > 0).float()
    # Cap the influence of path-loss extremes while retaining higher
    # weight on physically stronger accepted hypotheses.
    den = z.sum().clamp_min(1e-20)
    w = 1 + 3 * (z / den * max(1, int(y.sum()))).clamp(0, 4).float()
    positive = torch.nn.functional.softplus(-estimate)
    negative = torch.nn.functional.softplus(estimate)
    return (positive * y * w).sum() / (y * w).sum().clamp_min(1) + (
        negative * (1 - y)
    ).sum() / (1 - y).sum().clamp_min(1)


def recall(model, dataset):
    vals = []
    for _, (raw, phy, u, power) in dataset.items():
        rank = model(raw, phy, u)
        keep = torch.cat(
            [
                ids[rank[ids].argsort(descending=True)[:8]]
                for i in range(40)
                if (ids := torch.where(u == i)[0]).numel()
            ]
        )
        vals.append(float(power[keep].sum() / power.sum().clamp_min(1e-20)))
    return float(np.mean(vals))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def fit(method, pack, out, epochs):
    out.mkdir(parents=True, exist_ok=False)
    train = load(pack / "train")
    val = load(pack / "validation")
    ledger = []
    champions = []
    for seed in (1337, 2027):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = ChainScore(method).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        best = -1.0
        for ep in range(epochs):
            losses = []
            now = perf_counter()
            for k in rng.permutation(list(train)):
                raw, phy, u, power = train[k]
                opt.zero_grad(set_to_none=True)
                loss = objective(model(raw, phy, u), power)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite chain loss")
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            with torch.inference_mode():
                val_recall = recall(model, val)
            row = dict(
                seed=seed,
                epoch=ep + 1,
                seconds=perf_counter() - now,
                train_loss=float(np.mean(losses)),
                val_physical_energy_recall=val_recall,
            )
            print(method, row, flush=True)
            ledger.append(row)
            if val_recall > best:
                best = val_recall
                snapshot = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                champion = row
        champions.append((champion, snapshot))
    best, weights = max(champions, key=lambda r: r[0]["val_physical_energy_recall"])
    torch.save(weights, out / "best.pt")
    write(
        out / "fit.json",
        dict(
            **best,
            method=method,
            parameters=sum(x.numel() for x in model.parameters()),
            device=torch.cuda.get_device_name(0),
            training_groups=sorted(train),
            validation_groups=sorted(val),
            history=ledger,
        ),
    )


def score(pack, models, out, fold):
    out.mkdir(parents=True, exist_ok=False)
    dataset = load(pack / fold)
    nets = {}
    for k in ("data", "physical"):
        net = ChainScore(k).cuda().eval()
        net.load_state_dict(torch.load(models / k / "best.pt", weights_only=True))
        nets[k] = net
    with torch.inference_mode():
        for case, (x, p, u, _) in dataset.items():
            packet = {}
            for k, n in nets.items():
                n(x, p, u)
                timed = []
                for _ in range(6):
                    torch.cuda.synchronize()
                    t = perf_counter()
                    y = n(x, p, u)
                    torch.cuda.synchronize()
                    timed.append(perf_counter() - t)
                packet[k] = y.cpu().numpy()
                packet[k + "_seconds"] = np.median(timed)
            np.savez(out / f"{case}.npz", **packet)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("fit", "score"))
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--method", choices=("data", "physical"))
    p.add_argument("--fold", choices=("validation", "pilot"))
    p.add_argument("--epochs", type=int, default=18)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run support fitting on CUDA")
    torch.set_num_threads(1)
    if a.command == "fit":
        fit(a.method, a.pack, a.out, a.epochs)
    else:
        score(a.pack, a.models, a.out, a.fold)
