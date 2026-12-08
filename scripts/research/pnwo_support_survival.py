"""Assess a learned survival gate on held-out independently finite anchor chains."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np


def prepare(out):
    from nwt_native_support import SpecularFaces
    from pnwo_dynamic_corpus import ASSETS
    from pnwo_dynamic_dataset import DEFAULT_HIT
    from pnwo_high_order import FirstHit, Mesh, Scene
    from pnwo_support_graph import CandidateGraph, past_routes, validated
    from pnwo_support_study import data

    out.mkdir(parents=True, exist_ok=False)
    mesh = None
    for split in ("train", "validation"):
        d = out / split
        d.mkdir()
        for case, cfg, poses, _, _, anchor, _ in data(split):
            if mesh is None:
                mesh = Mesh(cfg, FirstHit(DEFAULT_HIT), "full64")
                catalog = SpecularFaces(cfg, ASSETS)
            graph = CandidateGraph(mesh, catalog)
            graph.scene = Scene(mesh, poses[0]["actors"][0])
            routes = past_routes(graph.scene, catalog, anchor, poses[0])
            graph.rows = [
                (u, word) for u, rs in enumerate(routes) for word in sorted(rs)
            ]
            if not graph.rows:
                continue
            fields, pos, _ = validated(graph.scene, routes, poses, cfg)
            index = defaultdict(list)
            if fields:
                for i, (u, w) in enumerate(
                    zip(fields["u"], fields["plane"], strict=True)
                ):
                    index[int(u), tuple(w[w >= 0])].append(i)
            targets = np.zeros((len(poses), len(graph.rows)), dtype=float)
            for j, key in enumerate(graph.rows):
                ix = index.get(key)
                if ix:
                    tx = fields["tx"][ix]
                    power = abs(fields["gain"][ix]) ** 2
                    for k, p in enumerate(pos):
                        targets[k, j] = power[np.isin(tx, p)].sum()
            for i in range(1, len(poses)):
                graph.states = [poses[0], poses[i]]
                x, p, _ = graph.features()
                np.savez(
                    d / f"{case}-{i}.npz",
                    x=x,
                    physics=p,
                    users=np.array([u for u, _ in graph.rows]),
                    energy=targets[i],
                    prior=targets[0] > 0,
                )
            print(split, case, flush=True)


def fit(pack, out):
    import json
    from time import perf_counter

    import torch
    from pnwo_support_fit import ChainScore, objective, write

    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)

    def load(key):
        rows = []
        for p in sorted((pack / key).glob("*.npz")):
            with np.load(p, allow_pickle=False) as n:
                rows.append(
                    tuple(
                        torch.from_numpy(n[k]).cuda()
                        for k in ("x", "physics", "users", "energy", "prior")
                    )
                )
        return rows

    train, val = map(load, ("train", "validation"))
    epochs = []
    champion = None
    started = perf_counter()
    for seed in (1337, 2027):
        torch.manual_seed(seed)
        model = ChainScore("physical").cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        for ep in range(10):
            for x, p, u, y, _ in train:
                opt.zero_grad(set_to_none=True)
                loss = objective(model(x, p, u), y)
                loss.backward()
                opt.step()
            with torch.inference_mode():
                v = float(
                    np.mean(
                        [float(objective(model(x, p, u), y)) for x, p, u, y, _ in val]
                    )
                )
            row = dict(seed=seed, epoch=ep + 1, validation_loss=v)
            epochs.append(row)
            if champion is None or v < champion[0]:
                champion = (
                    v,
                    row,
                    {
                        k: w.detach().cpu().clone()
                        for k, w in model.state_dict().items()
                    },
                )
    model.load_state_dict(champion[2])
    total = fn = fp = tn = td = fd = md = 0
    power = missed_power = 0.0
    with torch.inference_mode():
        for x, p, u, y, prior in val:
            active = y > 0
            keep = model(x, p, u) >= 0  # frozen 0.5 activation threshold
            total += len(y)
            fn += int((active & ~keep).sum())
            fp += int((~active & keep).sum())
            tn += int((~active & ~keep).sum())
            death = prior & ~active
            forecast = prior & ~keep
            td += int((death & forecast).sum())
            fd += int((~death & forecast).sum())
            md += int((death & ~forecast).sum())
            power += float(y.sum())
            missed_power += float(y[~keep].sum())
    ck = out.with_suffix(".pt")
    if ck.exists():
        raise FileExistsError(ck)
    torch.save(champion[2], ck)
    report = dict(
        selection=champion[1],
        timing_s=perf_counter() - started,
        total=total,
        fn=fn,
        fp=fp,
        true_rejected=tn,
        checks_skipped=(fn + tn) / total,
        independently_valid_energy_missed=missed_power / max(power, 1e-20),
        diagnosed_deaths=td,
        missed_deaths=md,
        false_deaths=fd,
        death_F1=2 * td / max(2 * td + md + fd, 1),
        scope="Shadow gate. Physics verifies each RX/chain across the Full64 aperture. Gate never alters the online benchmark.",
        epochs=epochs,
    )
    write(out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "epochs"}), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "fit"))
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    prepare(a.pack) if a.command == "prepare" else fit(a.pack, a.out)
