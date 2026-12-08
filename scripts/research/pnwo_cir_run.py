"""Train and compare CIR transport on the same route-disjoint sparse anchors."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from pnwo_anchor_model import green
from pnwo_anchor_train import metrics, read, save, sha, unseen_ports
from pnwo_cir_operator import FEATURES, Operator, objective

STUDY = Path("artifacts/neural_sim_v3/production-01/cir-continuous-operator-v3")
LEARNED = ("wave", "fourier")
METHODS = ("tangent", "physical", "rank", *LEARNED)
SEEDS = (1337, 2027)


def load(pack, split, device):
    folder = pack / split
    rows = {}
    for name, expected in read(folder / "manifest.json")["paths"].items():
        p = folder / f"{name}.npz"
        if sha(p) != expected:
            raise ValueError(f"Changed CIR pack: {p}")
        with np.load(p, allow_pickle=False) as f:
            d = {k: torch.from_numpy(f[k]).to(device) for k in FEATURES}
            d["budget"] = int(f["budget"])
            rows[name] = (
                d,
                torch.from_numpy(f["H"]).to(device),
                torch.from_numpy(f["support"]).to(device),
            )
    return rows


def rank_projector(samples):
    total = 0
    for d, h, _ in samples.values():
        ref = green(d)
        e = ((h - ref * d["direct"][..., None]) / ref).reshape(len(h), 40, 16, 4, -1)
        # Fit a frequency-invariant, complex aperture subspace on train only.
        z = e.permute(2, 0, 1, 4, 3).reshape(16, -1, 4)
        total = total + z.mH @ z / z.abs().square().sum(
            dim=(1, 2), keepdim=True
        ).clamp_min(1e-16)
    _, vectors = torch.linalg.eigh(total)
    basis = vectors[:, :, -2:]
    return basis @ basis.mH


def scalar_summary(values):
    return dict(
        median=float(np.median(values)),
        p95=float(np.quantile(values, 0.95)),
        mean=float(np.mean(values)),
        n=len(values),
    )


def train(model, train_rows, val, seed, epochs):
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    best = None
    rng = np.random.default_rng(seed)
    logs = []
    keys = list(train_rows)
    for epoch in range(epochs):
        start = perf_counter()
        losses = []
        for k in rng.permutation(keys):
            d, h, s = train_rows[k]
            opt.zero_grad(set_to_none=True)
            prediction, actor = model(d)
            loss = objective(prediction, actor, h, s)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {model.method} objective at {k}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            vals = [float(objective(*model(d), h, s)) for d, h, s in val.values()]
        torch.cuda.synchronize()
        row = dict(
            method=model.method,
            seed=seed,
            epoch=epoch + 1,
            seconds=perf_counter() - start,
            train=float(np.mean(losses)),
            val=float(np.mean(vals)),
        )
        logs.append(row)
        print(json.dumps(row), flush=True)
        if best is None or row["val"] < best[0]["val"]:
            best = (
                row,
                {k: x.detach().cpu().clone() for k, x in model.state_dict().items()},
            )
    return best, logs


def token_f1(truth, pred):
    t = int((truth & pred).sum())
    f = int((~truth & pred).sum())
    miss = int((truth & ~pred).sum())
    return dict(
        F1=2 * t / max(2 * t + f + miss, 1),
        precision=t / max(t + f, 1),
        recall=t / max(t + miss, 1),
        true_events=int(truth.sum()),
        predicted_events=int(pred.sum()),
    )


def events(states):
    expected = []
    predicted = []
    prev = None
    for key, (native, estimate) in states.items():
        route = key.rsplit("-frame-", 1)[0]
        now = (native.reshape(40, 16, 4).any(-1), estimate.reshape(40, 16, 4).any(-1))
        if prev is not None and prev[0] == route:
            for records, start, end in (
                (expected, prev[1][0], now[0]),
                (predicted, prev[1][1], now[1]),
            ):
                records.append(np.stack((~start & end, start & ~end)))
        prev = route, now
    if not expected:
        return {}
    return {
        name: token_f1(np.asarray(expected)[:, i], np.asarray(predicted)[:, i])
        for i, name in enumerate(("birth", "death"))
    }


@torch.inference_mode()
def evaluate(models, held, basis, out=None):
    rows = {}
    agg = defaultdict(lambda: defaultdict(list))
    parity = defaultdict(dict)
    for case, (d, h, s) in held.items():
        row = {}
        for name, model in models.items():
            model(d, basis)
            ms = []
            for _ in range(5):
                torch.cuda.synchronize()
                start = perf_counter()
                p, a = model(d, basis)
                torch.cuda.synchronize()
                ms.append(1000 * (perf_counter() - start))
            m = metrics(p, h, unseen_ports(2, h.device))
            m["three_arms_cuda_ms"] = median(ms)
            active = a.abs().square().mean(-1).sqrt() > 1.0e-8
            parity[name][case] = (s[0].cpu().numpy(), active[0].cpu().numpy())
            row[name] = m
            for k, v in m.items():
                if k not in (
                    "arm",
                    "native_rates",
                    "proxy_rates",
                    "pairwise_preference",
                ):
                    agg[name][k].extend(v if isinstance(v, list) else [v])
            if out is not None and name in ("tangent", "physical", "wave"):
                np.savez_compressed(
                    out / f"{case}-{name}.npz",
                    pred=p.cpu().numpy(),
                    actor=active.cpu().numpy(),
                )
        rows[case] = row
    return dict(
        rows=rows,
        summary={
            k: {
                a: scalar_summary([i for i in v if i is not None]) for a, v in g.items()
            }
            for k, g in agg.items()
        },
        event_detection={k: events(v) for k, v in parity.items()},
    )


def run(a):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("V3 training is a CUDA experiment")
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    train_rows = load(a.pack, "train", device)
    val = load(a.pack, "validation", device)
    projector = rank_projector(train_rows)
    models = {k: Operator(k).to(device) for k in METHODS}
    args = dict(
        epochs=a.epochs,
        device=torch.cuda.get_device_name(0),
        seeds=list(SEEDS),
        learning_rate=0.0005,
        common_pilots=32,
    )
    chosen = {}
    for name in LEARNED:
        logs = []
        trials = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            best, history = train(
                Operator(name).to(device), train_rows, val, seed, a.epochs
            )
            logs.extend(history)
            trials.append(best)
        champion, weights = min(trials, key=lambda x: x[0]["val"])
        models[name].load_state_dict(weights)
        ck = a.out / (name + ".pt")
        torch.save(weights, ck)
        chosen[name] = dict(
            **champion,
            sha256=sha(ck),
            parameters=sum(p.numel() for p in models[name].parameters()),
        )
        save(a.out / (name + "-epochs.json"), logs)
    torch.save(projector.cpu(), a.out / "projector.pt")
    save(
        a.out / "frozen.json",
        dict(
            **args,
            models=chosen,
            source_sha256=sha(Path(__file__)),
            operator_sha256=sha(Path(__file__).with_name("pnwo_cir_operator.py")),
            train=sha(a.pack / "train/manifest.json"),
            validation=sha(a.pack / "validation/manifest.json"),
        ),
    )
    for split, held in (
        ("validation", val),
        ("historical-develop", load(a.pack, "test", device)),
    ):
        folder = a.out / split
        folder.mkdir()
        result = evaluate(models, held, projector, folder)
        save(a.out / (split + ".json"), result)
        print(split, "complete", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, default=STUDY / "pack")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=12)
    run(p.parse_args())
