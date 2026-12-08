"""Distill fine geometry waves into coarse complex surface interactions."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn


C = 299792458.0


class Jones(nn.Module):
    def __init__(self, width=40):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(11, width, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(width, width, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(width, 8, dtype=torch.float64),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        d = self.layers(x).tanh().reshape(*x.shape[:-1], 2, 2, 2)
        return 0.35 * torch.view_as_complex(d)


class Packet:
    def __init__(self, filename, device):
        with np.load(filename, allow_pickle=False) as f:
            self.data = {k: torch.as_tensor(f[k], device=device) for k in f.files}
        d = self.data
        frequency = d["offsets"] + d["carrier"]
        self.orders = {}
        for order in range(4):
            p = f"o{order}_"
            if p + "link" not in d:
                continue
            group = {k.removeprefix(p): v for k, v in d.items() if k.startswith(p)}
            length = group.pop("length")[:, None]
            group["phase"] = (
                C
                / (4 * np.pi * d["carrier"] * length)
                * torch.exp(-2j * np.pi * length * frequency[None] / C)
            )
            self.orders[order] = group
        self.shape = (*map(int, d["dims"].tolist()), len(frequency))
        self.gather = d["inverse"].long()
        self.total_patches = len(d["ids"])

    def run(self, network=None, telemetry=False):
        d = self.data
        nr, nt, k = self.shape
        full = torch.zeros(
            (nr * nt, k), dtype=torch.complex128, device=d["carrier"].device
        )
        stats = {}
        for order, group in self.orders.items():
            link = group["link"].long()
            if order:
                source = group["source"].to(torch.complex128)
                receive = group["receiver"].to(torch.complex128)
                if network is not None:
                    matrix = network(group["features"])
                else:
                    matrix = None
                if telemetry and matrix is not None:
                    matrix.retain_grad()
                wave = source
                incoming_energy, correction_energy, output_energy = [], [], []
                connected = set()
                for i in range(order):
                    if i:
                        wave = (
                            group["transport"][:, i - 1].to(torch.complex128)
                            @ wave[..., None]
                        )[..., 0]
                    reflected = group["reflection"][:, i] * wave
                    if matrix is not None:
                        correction = (matrix[:, i] @ wave[..., None])[..., 0]
                    else:
                        correction = torch.zeros_like(wave)
                    if telemetry:
                        incoming_energy.append(
                            float(wave.detach().abs().square().sum())
                        )
                        correction_energy.append(
                            float(correction.detach().abs().square().sum())
                        )
                        output_energy.append(
                            float(
                                (reflected + correction).detach().abs().square().sum()
                            )
                        )
                        live = wave.detach().abs().square().sum(-1) > 1e-28
                        connected.update(group["surface_ids"][live, i].tolist())
                    wave = reflected + correction
                scalar = (receive * wave).sum(-1)
                if telemetry:
                    stats[str(order)] = dict(
                        incoming_energy=incoming_energy,
                        neural_energy=correction_energy,
                        output_energy=output_energy,
                        active_nodes=sorted(connected),
                        actor_bounces=group["actor_bounces"],
                        matrix=matrix,
                    )
            else:
                scalar = group["direct"]
            value = scalar[:, None] * group["phase"]
            full = full.index_add(0, link, value)
        return full.reshape(nr, nt, k)[:, self.gather].permute(1, 0, 2, 3), stats


def loss(y, target):
    energy = target.abs().square().flatten(1).sum(1)
    absolute = (
        (y - target).abs().square().flatten(1).sum(1) / energy.clamp_min(1e-30)
    ).mean()
    delta = target[1:] - target[:1]
    error = y[1:] - y[:1] - delta
    paired = (
        error.abs().square().flatten(1).sum(1)
        / (delta.abs().square().flatten(1).sum(1) + 1e-10 * energy[0]).clamp_min(1e-30)
    ).mean()
    return absolute, paired


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load(folder, device):
    result = {}
    for file in sorted(folder.glob("*-targets.npz")):
        name = file.name.removesuffix("-targets.npz")
        with np.load(file, allow_pickle=False) as f:
            teacher = max((int(k) for k in f.files if k.isdigit()))
            native, high = [
                torch.as_tensor(f[k], device=device) for k in ("native", str(teacher))
            ]
        result[name] = (
            Packet(folder / f"{name}-coarse.npz", device),
            native,
            high,
            teacher,
        )
    if not result:
        raise ValueError(f"Missing prepared groups at {folder}")
    return result


def gradients(model, packet, metrics):
    weights = {
        name: float(p.grad.norm())
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    tables = {}
    for order, row in metrics.items():
        actor = row.pop("actor_bounces")
        matrix = row.pop("matrix")
        if matrix is not None:
            gradient = matrix.grad
            row["scatter_gradient_norm_by_hop"] = [
                float(gradient[:, i].norm()) for i in range(gradient.shape[1])
            ]
            row["actor_gradient_norm_by_hop"] = [
                float(gradient[actor[:, i], i].norm()) for i in range(gradient.shape[1])
            ]
        row["effective_active_proportion"] = (
            len(row["active_nodes"]) / packet.total_patches
        )
        tables[order] = row
    return dict(weights=weights, orders=tables)


def fit(args, data, validation, device, target_kind):
    model = Jones().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batches = list(data.values())
    target_id = 1 if target_kind == "native" else 2
    random = np.random.default_rng(args.seed)
    best = float("inf")
    records = []
    for epoch in range(args.epochs):
        begin = perf_counter()
        train = []
        telemetry = None
        for j, k in enumerate(random.permutation(len(batches))):
            packet = batches[k][0]
            target = batches[k][target_id]
            optimizer.zero_grad(set_to_none=True)
            forecast, metrics = packet.run(model, telemetry=(j == 0))
            a, b = loss(forecast, target)
            objective = a + 0.5 * b
            if objective.requires_grad:
                objective.backward()
            if j == 0:
                telemetry = gradients(model, packet, metrics)
            if objective.requires_grad:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            train.append([float(a.detach()), float(b.detach())])
        with torch.inference_mode():
            observed = [
                list(map(float, loss(row[0].run(model)[0], row[target_id])))
                for row in validation.values()
            ]
        v = np.mean(observed, axis=0)
        row = dict(
            epoch=epoch + 1,
            train=np.mean(train, axis=0).tolist(),
            validation=v.tolist(),
            wall_s=perf_counter() - begin,
            telemetry=telemetry,
        )
        records.append(row)
        print(
            json.dumps(
                dict(
                    target=target_kind,
                    **{k: x for k, x in row.items() if k != "telemetry"},
                ),
                allow_nan=False,
            ),
            flush=True,
        )
        if v @ [1.0, 0.5] < best:
            best = float(v @ [1.0, 0.5])
            selected = {
                k: x.detach().cpu().clone() for k, x in model.state_dict().items()
            }
            best_epoch = epoch + 1
    model.load_state_dict(selected)
    torch.save(
        dict(
            weights=selected,
            seed=args.seed,
            supervision=target_kind,
            best_epoch=best_epoch,
        ),
        args.out / f"{target_kind}.pt",
    )
    return model, dict(
        history=records,
        best_epoch=best_epoch,
        parameters=sum(p.numel() for p in model.parameters()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if min(a.epochs, a.threads) < 1:
        p.error("Use positive epochs and threads")
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.ones(1, device=device).item()
    a.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    groups = load(a.study / "train", device)
    validation = load(a.study / "validation", device)
    sync(device)
    report = dict(
        prepared_fields_s=perf_counter() - start,
        device=str(device),
        runs={},
        train_groups=list(groups),
        val_groups=list(validation),
        fine_reference_kind="higher-resolution deterministic geometric optics",
        seed=a.seed,
    )
    models = {}
    for target in ("teacher", "native"):
        torch.manual_seed(a.seed)
        models[target], report["runs"][target] = fit(
            a, groups, validation, device, target
        )
    with torch.inference_mode():
        for name, (packet, native, fine, resolution) in validation.items():
            result = dict(native=native.cpu().numpy(), teacher=fine.cpu().numpy())
            for label, model in [("coarse", None), *models.items()]:
                seconds = []
                for _ in range(3):
                    start = perf_counter()
                    x, _ = packet.run(model)
                    sync(device)
                    seconds.append(perf_counter() - start)
                key = {"teacher": "distilled", "native": "learned_native"}.get(
                    label, label
                )
                result[key] = x.cpu().numpy()
                report.setdefault("latency", {}).setdefault(name, {})[label] = dict(
                    wave_s_median=float(np.median(seconds)), fine_count=resolution
                )
            np.savez(a.out / f"{name}.npz", **result)
    report["peak_allocated_GPU_bytes"] = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )
    (a.out / "fit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
