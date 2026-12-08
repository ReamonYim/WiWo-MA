"""Fit CST candidates on development routes and publish a hash-bound freeze."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from pnwo_cst_model import ChannelOperator, Design

SOURCE = Path(__file__).resolve()
MODEL = SOURCE.with_name("pnwo_cst_model.py")
DATA = SOURCE.with_name("pnwo_cst_data.py")
QUERY_KEYS = (
    "env",
    "scene",
    "temporal",
    "query",
    "direct",
    "carrier_factor",
    "delay_s",
)
FIELDS = ("query", "direct", "carrier_factor", "delay_s", "candidate")


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def open_fold(pack, split, device, freeze=None):
    base = pack / split
    receipt = read(base / "manifest.json")
    if receipt["split"] != split or (
        split == "test"
        and (freeze is None or receipt["freeze_sha256"] != digest(freeze))
    ):
        raise ValueError(
            "Fold payload cannot be opened without the matching evaluation lock"
        )
    out = []
    for key, checksum in receipt["paths"].items():
        p = base / f"{key}.npz"
        if digest(p) != checksum:
            raise ValueError(f"Changed pack {p}")
        with np.load(p, allow_pickle=False) as src:
            d = {
                k: torch.as_tensor(src[k], device=device)
                for k in src.files
                if src[k].dtype.kind not in "SU"
            }
            d.update(route=str(src["route"]), event=str(src["event"]), id=key)
        if d["H"].shape != (3, 40, 64, 64):
            raise ValueError("Expected native Full64 layout")
        out.append(d)
    if len(out) != {"train": 24, "validation": 12, "test": 12}[split]:
        raise ValueError("Unexpected fold population")
    return out, receipt


def operator_inputs(data, spec, rx=slice(None), tx=slice(None)):
    values = {k: data[k] for k in QUERY_KEYS}
    if spec.candidate:
        values["candidate"] = data["candidate"]
    values["env"], values["scene"] = (values[k][rx] for k in ("env", "scene"))
    for key in FIELDS:
        if key in values:
            values[key] = values[key][:, rx][:, :, tx]
    return values


def power(h):
    return (h.real.square() + h.imag.square()).sum()


def loss_ratio(h, t, floor=1e-22):
    return power(h - t) / power(t).clamp_min(floor)


def differences(h):
    return h[1:] - h[:1]


def binary_loss(logit, y, known):
    pos, neg = known & y, known & ~y
    return 0.5 * (
        (F.softplus(-logit[pos]).sum() / pos.sum().clamp_min(1))
        + F.softplus(logit[neg]).sum() / neg.sum().clamp_min(1)
    )


def indices(cfg, device):
    coarse = torch.as_tensor(
        np.rint(np.linspace(0, 63, cfg["train_tones"])).astype(np.int64), device=device
    )
    ports = torch.tensor(
        [4 * i + j for i in range(16) for j in cfg["train_element_indices"]],
        device=device,
    )
    return coarse, ports


def observed(data, rx, tx, tone):
    return data["H"][:, rx][:, :, tx][..., tone]


def scores(model, frames, tones, tx):
    with torch.inference_mode():
        rows = []
        for d in frames:
            p, _ = model(operator_inputs(d, model.spec, tx=tx), d["offsets"][tones])
            y = observed(d, slice(None), tx, tones)
            rows.append(
                torch.stack(
                    (
                        loss_ratio(p, y),
                        loss_ratio(
                            differences(p),
                            differences(y),
                            (power(y) * 1e-10).clamp_min(1e-22),
                        ),
                    )
                )
            )
        a, dh = np.median(torch.stack(rows).cpu().numpy(), axis=0)
    return dict(csi_nmse=float(a), delta_nmse=float(dh), score=float(a + 0.35 * dh))


def single_loss(model, d, x, rx, tx, tones, cfg, train_entry_power):
    f = d["offsets"][tones]
    p, z = model(x, f)
    y = observed(d, rx, tx, tones)
    w = cfg["loss"]
    # Retain zero-power examples with a stable, training-only normalizer.
    ref = train_entry_power * y.numel()
    loss = w["absolute"] * loss_ratio(p, y, 0.01 * ref) + w["movement"] * loss_ratio(
        differences(p), differences(y), 0.001 * ref
    )
    mask = d["actor_known"][:, rx][:, :, tx]
    target = d["actor_target"][:, rx][:, :, tx]
    loss = loss + w["actor_support"] * binary_loss(z, target, mask)
    report = dict(
        y=y, pred=p, flags=d["los_target"][:, rx][:, :, tx], known=mask, active=target
    )
    if model.spec.sobolev:
        # Only compare intra-panel directions at fixed physical orientation.
        loc = d["tx"][:, tx]
        space = torch.linalg.vector_norm(loc[:, 1::2] - loc[:, ::2], dim=-1)[
            :, None, :, None
        ]
        grad_s = lambda a: (a[:, :, 1::2] - a[:, :, ::2]) / space.clamp_min(1e-6)
        grad_f = lambda a: a.diff(dim=-1) / (f.diff() / 1e6)
        loss = loss + w["spatial"] * loss_ratio(
            grad_s(p), grad_s(y), 0.01 * ref / (0.107**2)
        )
        loss = loss + w["frequency"] * loss_ratio(grad_f(p), grad_f(y), 0.01 * ref)
    return loss, report


def temporal_loss(past, now, previous, current, near, spec, train_entry_power):
    dt = current["timestamp"] - previous["timestamp"]
    if dt <= 0 or current["route"] != previous["route"]:
        raise ValueError("Temporal supervision crosses a trajectory boundary")
    mask = torch.ones_like(now["flags"])
    if spec.event_mask:
        observed_event = (
            past["known"] & now["known"] & (past["active"] != now["active"])
        )
        unresolved_near_vehicle = near & ~(past["known"] & now["known"])
        mask = (
            (past["flags"] == now["flags"]) & ~observed_event & ~unresolved_near_vehicle
        )
    # Only derivatives of matched arm/port pairs are compared.
    dp = ((now["pred"] - past["pred"]) / dt)[mask]
    dy = ((now["y"] - past["y"]) / dt)[mask]
    return loss_ratio(
        dp, dy, 0.01 * train_entry_power * now["y"].numel()
    ), mask.float().mean()


def train(
    model, train_rows, validation, cfg, device, name, directory, train_entry_power
):
    rng = np.random.default_rng(cfg["seed"])
    bins, ports = indices(cfg, device)
    paths = defaultdict(list)
    for row in train_rows:
        paths[row["route"]].append(row)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-5
    )
    log, best = [], None
    started = perf_counter()
    destination = directory / f"{name}.pt"
    for epoch in range(cfg["epochs"]):
        groups = []
        for route in paths.values():
            grouped = [route[i : i + 2] for i in range(epoch % 2, len(route), 2)]
            if epoch % 2:
                grouped.insert(0, route[:1])
            groups.extend(grouped)
        model.train()
        costs, stable = [], []
        for step in rng.permutation(len(groups)):
            rows = groups[step]
            sample = torch.as_tensor(
                np.sort(rng.choice(40, cfg["rx_per_step"], replace=False)),
                device=device,
            )
            inputs = [operator_inputs(row, model.spec, sample, ports) for row in rows]
            terms = [
                single_loss(
                    model, row, inp, sample, ports, bins, cfg, train_entry_power
                )
                for row, inp in zip(rows, inputs, strict=True)
            ]
            loss = sum(t[0] for t in terms) / len(terms)
            if model.spec.sobolev and len(terms) == 2:
                near = torch.linalg.vector_norm(
                    inputs[-1]["query"][..., 6:9], dim=-1
                ) < (5.0 / 30)
                tl, keep = temporal_loss(
                    terms[0][1], terms[1][1], *rows, near, model.spec, train_entry_power
                )
                loss = loss + cfg["loss"]["temporal"] * tl
                stable.append(float(keep))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            costs.append(float(loss.detach()))
        model.eval()
        item = dict(
            epoch=epoch + 1,
            train_loss=float(np.mean(costs)),
            stable_temporal_fraction=float(np.mean(stable)) if stable else None,
            wall_s=perf_counter() - started,
            **scores(model, validation, bins, ports),
        )
        if best is None or item["score"] < best["score"]:
            tmp = destination.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(destination)
            best = item
        log.append(item)
        print(name, item, flush=True)
    return dict(
        checkpoint=destination.name,
        sha256=digest(destination),
        design=asdict(model.spec),
        parameters=sum(p.numel() for p in model.parameters()),
        best=best,
        epochs=log,
    )


def validate_design(cfg):
    if cfg["train_element_indices"] != [0, 3] or not 4 <= cfg["train_tones"] < 64:
        raise ValueError(
            "This pilot fixes the physical training aperture to diagonal port pairs"
        )
    if not 1 <= cfg["rx_per_step"] <= 40 or cfg["epochs"] < 1:
        raise ValueError("Invalid training coverage")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "validate"))
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--config", type=Path, default=SOURCE.with_name("pnwo_cst_config.json")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            p.error("CUDA is unavailable in this namespace")
        torch.arange(4, device=device).square().sum().item()
    if a.stage == "validate":
        freeze = a.out / "frozen.json"
        locked = read(freeze)
        val, receipt = open_fold(a.pack, "validation", device)
        if (
            digest(a.pack / "validation/manifest.json")
            != locked["development_sha256"]["validation"]
            or receipt["plan_sha256"] != locked["data_plan_sha256"]
        ):
            raise ValueError("Validation binding changed")
        bins, ports = indices(locked["config"], device)
        stats = {
            name: scores(load_model(a.out, locked, name, device), val, bins, ports)
            for name in locked["models"]
        }
        save(
            a.out / "validation.json", dict(freeze_sha256=digest(freeze), metrics=stats)
        )
        return
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "frozen.json").exists():
        raise FileExistsError("This run is already frozen")
    cfg = read(a.config)
    validate_design(cfg)
    training, tr = open_fold(a.pack, "train", device)
    validation, val = open_fold(a.pack, "validation", device)
    if tr["plan_sha256"] != val["plan_sha256"] or {d["route"] for d in training} & {
        d["route"] for d in validation
    }:
        raise ValueError("Overlap between training and validation trajectories")
    runtime = dict(
        device=str(device),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tones, ports = indices(cfg, device)
    train_entry_power = float(
        np.median(
            [
                float(power(row["H"][:, :, ports][..., tones]))
                / (3 * 40 * len(ports) * len(tones))
                for row in training
            ]
        )
    )
    state = dict(
        sources={p.name: digest(p) for p in (SOURCE, MODEL, DATA)},
        config_sha256=digest(a.config),
        config=cfg,
        train_entry_power=train_entry_power,
        runtime=runtime,
        data_plan_sha256=tr["plan_sha256"],
        development_sha256={
            s: digest(a.pack / s / "manifest.json") for s in ("train", "validation")
        },
    )
    prior = a.out / "fit.json"
    if prior.exists() and read(prior) != state:
        raise ValueError("Use a fresh study for a different fit configuration")
    save(prior, state)
    trained = {}
    for name, config in cfg["variants"].items():
        journal = a.out / f"{name}-epochs.json"
        if journal.is_file():
            record = read(journal)
            if record["sha256"] != digest(a.out / record["checkpoint"]):
                raise ValueError("Changed completed checkpoint")
        else:
            torch.manual_seed(cfg["seed"])
            model = ChannelOperator(Design(**config)).to(device)
            record = train(
                model, training, validation, cfg, device, name, a.out, train_entry_power
            )
            save(journal, record)
        trained[name] = {k: v for k, v in record.items() if k != "epochs"}
    if device.type == "cuda":
        runtime.update(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    save(
        a.out / "frozen.json",
        dict(
            **state,
            status="frozen",
            selection_folds=["train", "validation"],
            primary=cfg["primary"],
            models=trained,
            heldout_geometry_policy="build after freeze",
        ),
    )


def load_model(directory, locked, name, device):
    if locked["status"] != "frozen" or any(
        digest(p) != locked["sources"][p.name] for p in (SOURCE, MODEL, DATA)
    ):
        raise ValueError("Frozen implementation changed")
    spec = locked["models"][name]
    path = directory / spec["checkpoint"]
    if digest(path) != spec["sha256"]:
        raise ValueError("Frozen weights changed")
    model = ChannelOperator(Design(**spec["design"])).to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


if __name__ == "__main__":
    main()
