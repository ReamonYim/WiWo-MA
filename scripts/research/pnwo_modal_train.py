"""Order-shared modal closure with a coherent cross-panel environment latent."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from pnwo_spatial_train import C, basis, sync, synthesize


class ModalClosure(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.launch = nn.Linear(19, 16)
        self.deposit = nn.Linear(11, 16)
        self.coupling = nn.Linear(11, 16)
        # This block runs once per actor state and receiver, shared over
        # every transmitter panel and every path order.
        self.environment = nn.Sequential(
            nn.Linear(24, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 16),
        )
        self.output = nn.Linear(16, 2)
        with torch.no_grad():
            self.output.weight.mul_(0.01)
            self.output.bias.zero_()

    def forward(self, x, path, depth, env, group):
        h = torch.tanh(self.launch(x))
        incident = torch.tanh(self.deposit(path))
        response = 1 + 0.25 * torch.tanh(self.coupling(path))
        for j in range(3):
            outgoing = h * response[:, j] + 0.5 * incident[:, j]
            h = torch.where((depth > j)[:, None], outgoing, h)
        return self.output(torch.tanh(h + self.environment(env)[group]))


def load(path, device, with_target=True):
    keys = (
        "features",
        "bounces",
        "modes",
        "row",
        "coeff",
        "raw_coeff",
        "length",
        "raw_length",
        "carrier",
        "offsets",
        "base",
    ) + (("high",) if with_target else ())
    with np.load(path, allow_pickle=False) as f:
        return {k: torch.as_tensor(f[k], device=device) for k in keys}


def context(field):
    """Past/current seed-field moments, with no dense or native target input."""
    x = field["features"]
    link = field["row"]
    _, users, ports, _ = field["base"].shape
    n = field["base"].shape[0] * users
    grp = link // ports
    populations = torch.bincount(grp, minlength=n).clamp_min(1)
    features = torch.zeros((n, x.shape[1]), dtype=x.dtype, device=x.device).index_add_(
        0, grp, x
    )
    length = field["raw_length"]
    strength = (
        field["raw_coeff"]
        * C
        / (4 * torch.pi * field["carrier"] * length)
        * torch.exp(-2j * torch.pi * field["carrier"] / C * length)
    )
    coherent = torch.zeros(n * ports, dtype=strength.dtype, device=x.device).index_add_(
        0, link, strength
    )
    magnitude = torch.zeros(n * ports, dtype=x.dtype, device=x.device).index_add_(
        0, link, strength.abs()
    )
    coherent = coherent.reshape(n, ports)
    magnitude = magnitude.reshape(n, ports)
    high = torch.stack(
        (
            torch.log1p(magnitude.sum(1) * 1000),
            torch.log1p(coherent.abs().sum(1) * 1000),
            coherent.abs().sum(1) / magnitude.sum(1).clamp_min(1e-30),
            (magnitude > 0).double().mean(1),
            torch.log1p(populations),
        ),
        dim=1,
    )
    return torch.cat((features / populations[:, None], high), dim=1), grp


def operands(field, cal, raw_context=None):
    c, group = context(field) if raw_context is None else raw_context
    return (
        ((field["features"] - cal["x_mean"]) / cal["x_std"]).float(),
        field["bounces"].float(),
        field["modes"][:, 1],
        ((c - cal["ctx_mean"]) / cal["ctx_std"]).float(),
        group,
    )


def calibration(training):
    x = torch.cat([f["features"] for f, _ in training])
    c = torch.cat([v[0] for _, v in training])
    return {
        "x_mean": x.mean(0),
        "x_std": x.std(0, unbiased=False).clamp_min(0.05),
        "ctx_mean": c.mean(0),
        "ctx_std": c.std(0, unbiased=False).clamp_min(0.05),
    }


def loss(prediction, expected):
    residual = prediction - expected
    delta = residual[1:] - residual[:1]
    dy = expected[1:] - expected[:1]
    return residual.abs().square().sum() / expected.abs().square().sum().clamp_min(
        1e-30
    ) + delta.abs().square().sum() / dy.abs().square().sum().clamp_min(1e-30)


def fit(training, cal, width, kind, args, device):
    torch.manual_seed(args.seed)
    model = ModalClosure(width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    packets = [(f, operands(f, cal, c), basis(f, kind)) for f, c in training]
    rng = np.random.default_rng(args.seed)
    log = []
    start = perf_counter()
    for epoch in range(args.epochs):
        errors = []
        for j in rng.permutation(len(packets)):
            field, x, stable = packets[j]
            error = loss(synthesize(field, stable, model(*x), kind), field["high"])
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            errors.append(float(error.detach()))
        sync(device)
        log.append(
            dict(
                epoch=epoch + 1,
                loss=float(np.mean(errors)),
                elapsed_s=perf_counter() - start,
            )
        )
        print(width, kind, log[-1], flush=True)
    return model.eval(), log


def repeat(fn, device, warmup, repeats):
    for _ in range(warmup):
        fn()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        sync(device)
        start = perf_counter()
        result = fn()
        sync(device)
        times.append(perf_counter() - start)
    return result, dict(
        samples_s=times,
        median_s=float(np.median(times)),
        p95_s=float(np.quantile(times, 0.95)),
        peak_allocated=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        peak_reserved=torch.cuda.max_memory_reserved(device)
        if device.type == "cuda"
        else None,
    )


def load_models(checkpoint, device):
    with np.load(checkpoint, allow_pickle=False) as f:
        cal = {
            k.removeprefix("cal_"): torch.as_tensor(f[k], device=device)
            for k in f.files
            if k.startswith("cal_")
        }
        width = int(f["width"])
        models = {}
        for kind in ("physical", "data"):
            models[kind] = ModalClosure(width).to(device).eval()
            models[kind].load_state_dict(
                {
                    k: torch.as_tensor(f[kind + "_" + k], device=device)
                    for k in models[kind].state_dict()
                }
            )
    return models, cal, width


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--cpu-reference", type=Path)
    cli.add_argument("--width", type=int, default=8)
    cli.add_argument("--epochs", type=int, default=6)
    cli.add_argument("--seed", type=int, default=1701)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--memory-mib", type=int, default=4096)
    cli.add_argument("--warmup", type=int, default=3)
    cli.add_argument("--repeats", type=int, default=7)
    args = cli.parse_args()
    if min(args.width, args.epochs, args.warmup, args.repeats) < 1:
        cli.error("Use positive training and timing settings")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        frac = args.memory_mib * 2**20 / total
        if not 0 < frac <= 1:
            cli.error("GPU allocator limit must fit its device")
        torch.cuda.set_per_process_memory_fraction(frac, device)
    start = perf_counter()
    train_log = {}
    if args.checkpoint:
        models, cal, width = load_models(args.checkpoint, device)
    else:
        paths = sorted(args.pack.glob("train-*.npz"))
        if not paths:
            cli.error("Training input is missing")
        training = []
        for p in paths:
            f = load(p, device)
            training.append((f, context(f)))
        cal = calibration(training)
        models = {}
        width = args.width
        for kind in ("physical", "data"):
            models[kind], train_log[kind] = fit(
                training, cal, width, kind, args, device
            )
        fields = {
            f"{k}_{w}": v.detach().cpu().numpy()
            for k, m in models.items()
            for w, v in m.state_dict().items()
        }
        fields.update({f"cal_{k}": v.cpu().numpy() for k, v in cal.items()})
        np.savez(args.out / "weights.npz", width=width, **fields)
        del training, f
    fit_s = perf_counter() - start
    detail = {}
    with torch.inference_mode():
        for path in sorted(args.pack.glob("validation-*.npz")):
            host = load(path, torch.device("cpu"), with_target=False)

            def send():
                return {k: v.to(device) for k, v in host.items()}

            field = send()
            observations = {}
            if device.type == "cuda":
                copied, transfer_in = repeat(send, device, args.warmup, args.repeats)
                del copied
                observations["host_to_device"] = transfer_in
            outputs = {}
            for kind, model in models.items():
                if field["row"].numel() == 0:
                    value, readback = repeat(
                        lambda: field["base"].cpu().numpy(),
                        device,
                        args.warmup,
                        args.repeats,
                    )
                    outputs[kind] = value
                    observations[kind] = dict(
                        scope="full measured aperture, precomputed physical field",
                        network=None,
                        resident_full_propagation=None,
                        with_readback=readback,
                    )
                    continue
                packed = operands(field, cal)
                _, forward = repeat(
                    lambda: model(*packed), device, args.warmup, args.repeats
                )

                def propagation(model=model, kind=kind):
                    return synthesize(
                        field, basis(field, kind), model(*operands(field, cal)), kind
                    )

                value, route = repeat(propagation, device, args.warmup, args.repeats)
                _, transfer = repeat(
                    lambda: propagation().cpu().numpy(),
                    device,
                    args.warmup,
                    args.repeats,
                )
                outputs[kind] = value.cpu().numpy()
                observations[kind] = dict(
                    network=forward,
                    resident_full_propagation=route,
                    with_readback=transfer,
                )
            if args.cpu_reference:
                with np.load(args.cpu_reference / path.name, allow_pickle=False) as f:
                    for k, h in outputs.items():
                        expected = f[k]
                        np.testing.assert_allclose(h, expected, rtol=1e-5, atol=1e-10)
                        observations[k]["CPU_parity"] = dict(
                            CSI_max_abs=float(abs(h - expected).max()),
                            delta_max_abs=float(
                                abs(
                                    (h[1:] - h[:1]) - (expected[1:] - expected[:1])
                                ).max()
                            ),
                        )
            np.savez(args.out / path.name, **outputs)
            detail[path.name] = observations
    result = dict(
        parameters=sum(v.numel() for v in next(iter(models.values())).parameters()),
        environment_width=width,
        device=args.device,
        cpu_gpu_scope="Prepared geometry. No ray tracing or mechanics included",
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        seed=args.seed,
        epochs=args.epochs,
        warmups=args.warmup,
        repeats=args.repeats,
        offline_load_and_fit_s=fit_s,
        train=train_log,
        replay=detail,
    )
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
