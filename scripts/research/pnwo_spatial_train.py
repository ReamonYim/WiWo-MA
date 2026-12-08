"""Fit matched spatial modal models on Full64 finite-field development packets."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

C = 299792458.0


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def batches(paths, context):
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            yield {
                k: torch.as_tensor(f[k], device=context)
                for k in (
                    "features",
                    "row",
                    "coeff",
                    "raw_coeff",
                    "length",
                    "raw_length",
                    "base",
                    "high",
                    "carrier",
                    "offsets",
                )
            }


def basis(batch, kind):
    prefix = "" if kind == "physical" else "raw_"
    length = batch[prefix + "length"][:, None]
    coeff = batch[prefix + "coeff"][:, None]
    frequency = batch["carrier"] + batch["offsets"]
    return (
        C
        / (4 * torch.pi * batch["carrier"] * length)
        * coeff
        * torch.exp(-2j * torch.pi * (length / C) * frequency)
    )


def synthesize(batch, stable, outputs, kind):
    gain = 2 * torch.sigmoid(outputs[:, 0].double())[:, None]
    angle = outputs[:, 1].double().tanh()[:, None] * (torch.pi / 2)
    if kind == "physical":
        # The network outputs a local extra path length. All modes still use
        # continuous electromagnetic phase at the actual RF frequencies.
        ratio = 1 + batch["offsets"] / batch["carrier"]
        angle = -angle * ratio
        delay = -(angle[:, :1] / ratio[0]) * C / (2 * torch.pi * batch["carrier"])
        gain = gain * (batch["length"][:, None] / (batch["length"][:, None] + delay))
    rows = stable * gain * torch.exp(1j * angle)
    return (
        batch["base"]
        .reshape(-1, rows.shape[-1])
        .index_add(0, batch["row"], rows)
        .reshape(batch["base"].shape)
    )


def fit(paths, width, epochs, seed, device, kind):
    torch.manual_seed(seed)
    raw = list(batches(paths, device))
    feat = torch.cat([x["features"] for x in raw])
    center, spread = feat.mean(0), feat.std(0, unbiased=False).clamp(min=0.05)
    net = nn.Sequential(
        nn.Linear(center.numel(), width), nn.Tanh(), nn.Linear(width, 2)
    ).to(device)
    with torch.no_grad():
        net[-1].weight.mul_(0.01)
        net[-1].bias.zero_()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    prepared = []
    for batch in raw:
        prepared.append(
            (batch, ((batch["features"] - center) / spread).float(), basis(batch, kind))
        )
    del feat
    begin = perf_counter()
    log = []
    generator = np.random.default_rng(seed)
    for epoch in range(epochs):
        losses = []
        for i in generator.permutation(len(prepared)):
            batch, x, stable = prepared[i]
            high = batch["high"]
            delta = high[1:] - high[:1]
            prediction = synthesize(batch, stable, net(x), kind)
            diff = prediction - high
            numerator = torch.sum(torch.abs(diff) ** 2)
            denominator = torch.sum(torch.abs(high) ** 2).clamp_min(1e-30)
            error = torch.sum(torch.abs(diff[1:] - diff[:1]) ** 2)
            target = torch.sum(torch.abs(delta) ** 2).clamp_min(1e-30)
            loss = numerator / denominator + error / target
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        sync(device)
        log.append(
            dict(
                epoch=epoch + 1,
                loss=float(np.mean(losses)),
                elapsed_s=perf_counter() - begin,
            )
        )
        print(kind, seed, log[-1], flush=True)
    weights = {
        "W0": net[0].weight.detach().cpu().numpy(),
        "b0": net[0].bias.detach().cpu().numpy(),
        "W1": net[2].weight.detach().cpu().numpy(),
        "b1": net[2].bias.detach().cpu().numpy(),
        "center": center.cpu().numpy(),
        "spread": spread.cpu().numpy(),
    }
    return weights, log, sum(p.numel() for p in net.parameters())


def replay(pack, checkpoint, device):
    with np.load(checkpoint, allow_pickle=False) as z:
        weights = {k: torch.as_tensor(z[k], device=device) for k in z.files}
    bundle = next(batches([pack], device))
    with torch.no_grad():
        for kind in ("data", "physical"):
            x = (
                (bundle["features"] - weights[kind + "_center"])
                / weights[kind + "_spread"]
            ).float()
            start = perf_counter()
            p = weights
            z = torch.tanh(x @ p[kind + "_W0"].T + p[kind + "_b0"])
            value = synthesize(
                bundle,
                basis(bundle, kind),
                z @ p[kind + "_W1"].T + p[kind + "_b1"],
                kind,
            )
            sync(device)
            yield kind, value.cpu().numpy(), perf_counter() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit-mib", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--seed", type=int, default=701)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--cpu-reference", type=Path)
    args = p.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        mem = torch.cuda.get_device_properties(device).total_memory
        if not 0 < args.limit_mib * 2**20 <= mem:
            p.error("Invalid CUDA allocator limit")
        torch.cuda.set_per_process_memory_fraction(args.limit_mib * 2**20 / mem, device)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    validation = sorted(args.pack.glob("validation-*.npz"))
    if args.checkpoint:
        ckpt = args.checkpoint
    else:
        paths = sorted(args.pack.glob("train-*.npz"))
        if not paths or not validation:
            raise ValueError("Require distinct train and validation packets")
        trained = {}
        for kind in ("data", "physical"):
            weights, log, count = fit(
                paths, args.width, args.epochs, args.seed, device, kind
            )
            report[kind] = dict(
                parameters=count, epochs=log, train_packets=[p.name for p in paths]
            )
            trained.update({kind + "_" + k: v for k, v in weights.items()})
        ckpt = args.out / "weights.npz"
        np.savez(ckpt, **trained)
        (args.out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    observations = {}
    parity = {}
    for p in validation:
        rows = list(replay(p, ckpt, device))
        np.savez(args.out / p.name, **{k: y for k, y, _ in rows})
        observations[p.name] = {k: t for k, _, t in rows}
        if args.cpu_reference:
            with np.load(args.cpu_reference / p.name, allow_pickle=False) as ref:
                checked = {}
                for k, y, _ in rows:
                    np.testing.assert_allclose(y, ref[k], atol=1e-10, rtol=1e-5)
                    delta = (y[1:] - y[:1]) - (ref[k][1:] - ref[k][:1])
                    checked[k] = dict(
                        CSI_max_abs=float(np.max(np.abs(y - ref[k]))),
                        delta_max_abs=float(np.max(np.abs(delta))),
                    )
                parity[p.name] = checked
    (args.out / "trained.json").write_text(
        json.dumps(
            dict(
                device=args.device,
                seed=args.seed,
                width=args.width,
                results=report,
                replay_seconds=observations,
                CPU_parity=parity,
                peak_allocated=torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None,
                peak_reserved=torch.cuda.max_memory_reserved(device)
                if device.type == "cuda"
                else None,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
