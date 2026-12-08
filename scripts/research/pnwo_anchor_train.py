"""Fit and profile matched sparse-control operators without touching old experiments."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pnwo_anchor_model import AnchoredOperator, green, observed_ports, shared_control

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "artifacts/neural_sim_v3/production-01/physics-anchored-operator-v2"
FEATURES = (
    "tx",
    "query",
    "env",
    "scene",
    "delay_s",
    "carrier_factor",
    "direct",
    "offsets",
)
METHODS = ("physics", "fourier")
DEFAULT_CONFIG = ROOT / "configs/neural_sim_v3/physics-anchored-v2.json"


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for piece in iter(lambda: f.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, payload):
    draft = path.with_suffix(".draft")
    draft.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    draft.replace(path)


def fold(pack, split, device, require):
    folder = pack / split
    receipt = folder / "manifest.json"
    if require is not None and sha(receipt) != require:
        raise ValueError(f"Frozen {split} manifest changed")
    for label, expected in sorted(read(receipt)["paths"].items()):
        path = folder / (label + ".npz")
        if sha(path) != expected:
            raise ValueError(f"Pack checksum failed {path}")
        with np.load(path, allow_pickle=False) as file:
            sample = {k: torch.from_numpy(file[k]).to(device) for k in FEATURES}
            truth = torch.from_numpy(file["H"]).to(device)
        yield label, sample, truth


def nmse(x, y):
    return (x - y).abs().square().sum() / y.abs().square().sum().clamp_min(1e-21)


def differences(x):
    return x[1:] - x[:1]


def objective(h, t, unobserved, delta_weight):
    # Score withheld aperture ports; measured samples cannot improve training loss.
    p = h.index_select(2, unobserved)
    y = t.index_select(2, unobserved)
    absolute = nmse(p, y)
    dx, dy = differences(p), differences(y)
    # Native 100K labels are not converged. Avoid exploding near-null deltas.
    floor = y.abs().square().sum() * 1e-6
    relative = (dx - dy).abs().square().sum() / (
        dy.abs().square().sum() + floor
    ).clamp_min(1e-21)
    # Actual phase differences are taken modulo 2pi and weighted by field energy.
    dx_rot = p[1:] * p[:1].conj()
    dy_rot = y[1:] * y[:1].conj()
    alignment = (dx_rot * dy_rot.conj()).real / (dx_rot.abs() * dy_rot.abs()).clamp_min(
        1e-22
    )
    phase = (
        (1 - alignment.clamp(-1, 1)) * dy_rot.abs()
    ).sum() / dy_rot.abs().sum().clamp_min(1e-22)
    return absolute + delta_weight * relative + 0.03 * phase


def unseen_ports(n, device):
    keep = torch.ones(64, device=device, dtype=torch.bool)
    keep[observed_ports(n, device)] = False
    return keep.nonzero().flatten()


def synchronizer(device):
    return (
        (lambda: torch.cuda.synchronize(device))
        if device.type == "cuda"
        else (lambda: None)
    )


def rate(actual, beam):
    """Shannon sum-rate with estimated beams evaluated on the native channel."""
    h = actual.movedim(-1, 1)
    g = beam.movedim(-1, 1)
    w = g.conj() / torch.linalg.vector_norm(g, dim=-1, keepdim=True).clamp_min(1.0e-15)
    m = (h @ w.transpose(-2, -1)).abs().square() / actual.shape[1]
    d = m.diagonal(dim1=-2, dim2=-1)
    return torch.log2(1 + d / ((m.sum(-1) - d).clamp_min(0) + 1.0e-8)).mean(-2).sum(-1)


def metrics(h, t, unobserved):
    oracle = rate(t, t)
    estimates = rate(h, h)
    selected = estimates.argmax()
    pairs = torch.triu_indices(len(h), len(h), offset=1, device=h.device)
    true_diff = oracle[pairs[0]] - oracle[pairs[1]]
    pred_diff = estimates[pairs[0]] - estimates[pairs[1]]
    comparable = true_diff.abs() > 1e-6
    mask = t.abs() > t.abs().amax((-1, -2, -3), keepdim=True) * 1e-3
    phase = torch.angle(h * t.conj()).abs()
    phase = torch.where(h == 0, torch.full_like(phase, torch.pi), phase)
    return dict(
        CSI=[float(nmse(a, b)) for a, b in zip(h, t, strict=True)],
        unobserved_CSI=[
            float(nmse(a, b))
            for a, b in zip(
                h.index_select(2, unobserved),
                t.index_select(2, unobserved),
                strict=True,
            )
        ],
        Delta_H=[
            float(nmse(a, b))
            for a, b in zip(differences(h), differences(t), strict=True)
        ],
        unobserved_Delta_H=[
            float(nmse(a, b))
            for a, b in zip(
                differences(h).index_select(2, unobserved),
                differences(t).index_select(2, unobserved),
                strict=True,
            )
        ],
        phase_p95=[
            float(torch.quantile(a[m], 0.95)) if m.any() else None
            for a, m in zip(phase, mask, strict=True)
        ],
        deployed_rate=float(rate(t, h)[selected]),
        native_mrt_regret=float(oracle.max() - oracle[selected]),
        arm=int(selected),
        native_rates=[float(v) for v in oracle],
        proxy_rates=[float(v) for v in estimates],
        pairwise_preference=(
            float(
                (true_diff[comparable].sign() == pred_diff[comparable].sign())
                .float()
                .mean()
            )
            if comparable.any()
            else None
        ),
    )


def model_config(cfg, name):
    return dict(
        method=name,
        width=cfg["width"][name],
        budget=cfg["budget"],
        limit=cfg["limit"],
        directions=cfg["directions"],
    )


@torch.inference_mode()
def validate(model, frames, unobserved, delta_weight):
    loss = [
        float(
            objective(
                model(*shared_control(d, y, model.budget)), y, unobserved, delta_weight
            )
        )
        for _, d, y in frames
    ]
    return float(np.median(loss))


def fit(a, device):
    cfg = read(a.config)
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    cfg_sha = sha(a.config)
    sources = {s: sha(a.pack / s / "manifest.json") for s in ("train", "validation")}
    train = list(fold(a.pack, "train", device, sources["train"]))
    validation = list(fold(a.pack, "validation", device, sources["validation"]))
    if {x[0].rsplit("-frame-", 1)[0] for x in train} & {
        x[0].rsplit("-frame-", 1)[0] for x in validation
    }:
        raise ValueError("A route crossed the training/validation partition")
    unobserved = unseen_ports(cfg["budget"], device)
    delta_weight = cfg["delta_weight"]
    sync = synchronizer(device)
    frozen = {}
    for name in METHODS:
        best, trials = float("inf"), []
        for seed in cfg["seeds"]:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            spec = model_config(cfg, name)
            net = AnchoredOperator(**spec).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"])
            rng = np.random.default_rng(seed)
            for epoch in range(cfg["epochs"]):
                start = perf_counter()
                running = []
                net.train()
                for i in rng.permutation(len(train)):
                    _, d, t = train[i]
                    opt.zero_grad(set_to_none=True)
                    h = net(*shared_control(d, t, cfg["budget"]))
                    loss = objective(h, t, unobserved, delta_weight)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training objective")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    running.append(loss.detach())
                sync()
                train_s = perf_counter() - start
                vstart = perf_counter()
                net.eval()
                score = validate(net, validation, unobserved, delta_weight)
                sync()
                row = dict(
                    method=name,
                    seed=seed,
                    epoch=epoch + 1,
                    train_s=train_s,
                    validation_s=perf_counter() - vstart,
                    validation=score,
                    train=float(torch.stack(running).mean()),
                    allocated=(
                        torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda"
                        else 0
                    ),
                    reserved=(
                        torch.cuda.max_memory_reserved(device)
                        if device.type == "cuda"
                        else 0
                    ),
                )
                trials.append(row)
                print(json.dumps(row), flush=True)
                if score < best:
                    best = score
                    draft = out / f"{name}-pending.pt"
                    torch.save(
                        dict(
                            state=net.state_dict(),
                            spec=spec,
                            optimizer=opt.state_dict(),
                            seed=seed,
                            epoch=epoch + 1,
                        ),
                        draft,
                    )
                    draft.replace(out / f"{name}.pt")
        frozen[name] = dict(
            parameters=sum(w.numel() for w in net.parameters()),
            best_validation=best,
            sha=sha(out / f"{name}.pt"),
        )
        save(out / f"{name}-epochs.json", trials)
    save(
        out / "frozen.json",
        dict(
            config=cfg,
            config_sha=cfg_sha,
            sources=sources,
            device=str(device),
            torch=torch.__version__,
            physical_device=(
                torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
            ),
            models=frozen,
            code=code_hashes(),
            policy="Train/validation only. Legacy test is development diagnostic.",
        ),
    )


def code_hashes():
    return {
        name: sha(Path(__file__).with_name(name))
        for name in ("pnwo_anchor_model.py", "pnwo_anchor_train.py")
    }


def summarize(rows, names):
    results = {}
    for name in names:
        buckets = {}
        for record in rows.values():
            for key, value in record[name].items():
                if key in ("arm", "native_rates", "proxy_rates"):
                    continue
                vals = value if isinstance(value, list) else [value]
                buckets.setdefault(key, []).extend(x for x in vals if x is not None)
        results[name] = {
            k: dict(
                n=len(v),
                mean=float(np.mean(v)),
                median=float(np.median(v)),
                p95=float(np.quantile(v, 0.95)),
            )
            for k, v in buckets.items()
            if v
        }
    return results


@torch.inference_mode()
def assess(a, device):
    lockfile = a.model_dir / "frozen.json"
    lock = read(lockfile)
    if lock["code"] != code_hashes():
        raise ValueError("Frozen evaluation code has changed")
    if a.out.exists():
        raise FileExistsError(a.out)
    for split, key in lock["sources"].items():
        if sha(a.pack / split / "manifest.json") != key:
            raise ValueError(f"Training lineage changed {split}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cfg = lock["config"]
    nets = {
        "kernel": AnchoredOperator(method="kernel", budget=cfg["budget"]).to(device)
    }
    for name in METHODS:
        path = a.model_dir / f"{name}.pt"
        if sha(path) != lock["models"][name]["sha"]:
            raise ValueError("Frozen checkpoint changed")
        state = torch.load(path, map_location=device, weights_only=True)
        model = AnchoredOperator(**state["spec"]).to(device)
        model.load_state_dict(state["state"])
        nets[name] = model.eval()
    sync = synchronizer(device)
    unobserved = unseen_ports(cfg["budget"], device)
    rows = {}
    for case, d, y in fold(a.pack, a.split, device, lock["sources"].get(a.split)):
        inputs = shared_control(d, y, cfg["budget"])
        rows[case] = {}
        for name, net in nets.items():
            for _ in range(a.warmup):
                net(*inputs)
            times = []
            for _ in range(a.repeats):
                sync()
                start = perf_counter()
                h = net(*inputs)
                sync()
                times.append(perf_counter() - start)
            rows[case][name] = dict(
                metrics(h, y, unobserved), three_arm_inference_s=times
            )
    save(
        a.out,
        dict(
            frozen_sha=sha(lockfile),
            pack_sha=sha(a.pack / a.split / "manifest.json"),
            scope="development diagnostic only",
            device=str(device),
            rows=rows,
            summary=summarize(rows, nets),
            allocated=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            reserved=torch.cuda.max_memory_reserved(device)
            if device.type == "cuda"
            else None,
        ),
    )


def check(a, device):
    cfg = read(a.config)
    _, d, t = next(fold(a.pack, "validation", device, None))
    inputs = shared_control(d, t, 2)
    physical = AnchoredOperator("kernel").to(device)
    y = physical(*inputs)
    keep = unseen_ports(2, device)
    match = {}
    for name in METHODS:
        net = AnchoredOperator(**model_config(cfg, name)).to(device)
        h = net(*inputs)
        torch.testing.assert_close(h, y, atol=1e-9, rtol=1e-6)
        tampered = t.clone()
        tampered[1:] *= 23 + 1j
        check_input = shared_control(d, tampered, 2)
        torch.testing.assert_close(check_input[1], inputs[1], atol=0, rtol=0)
        loss = objective(h, t, keep, cfg["delta_weight"])
        loss.backward()
        grad = [w.grad for w in net.parameters() if w.grad is not None]
        if not all(g.isfinite().all() for g in grad) or not any(
            g.abs().max() > 0 for g in grad
        ):
            raise RuntimeError(f"Inactive physical update gradient for {name}")
        match[name] = dict(
            parameters=sum(p.numel() for p in net.parameters()),
            initial_max_diff=float((h.detach() - y).abs().max()),
            finite_nonzero_supervision_gradient=True,
            largest_gradient=float(max(g.abs().max() for g in grad)),
        )
    green_field = green(d) * d["direct"][..., None]
    empty = green_field[0].index_select(1, observed_ports(2, device))
    torch.testing.assert_close(physical(d, empty), green_field, atol=1e-9, rtol=1e-6)
    z = torch.tensor([1.0 + 1j, 2 - 1j], device=device) * 1e-4
    expected = torch.log2(1 + z.abs().square().sum() / 1e-8)
    torch.testing.assert_close(
        rate(z.reshape(1, 1, 2, 1), z.reshape(1, 1, 2, 1))[0], expected
    )
    receipt = dict(
        device=str(device),
        shape=list(y.shape),
        models=match,
        base_with_no_observed_scattering_identical=True,
        changing_nonpilot_truth_does_not_change_inputs=True,
        complex_mrt_normalization_check=True,
    )
    if a.dump is not None:
        with a.dump.open("xb") as handle:
            np.save(handle, y.detach().cpu().numpy(), allow_pickle=False)
    save(a.out, receipt)
    print(receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["fit", "evaluate", "check"])
    p.add_argument("--pack", type=Path, default=STUDY / "pack")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--dump", type=Path)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    device = torch.device(a.device)
    if a.out.exists():
        p.error("Use a new output")
    if a.command == "fit" and device.type != "cuda":
        p.error("Formal fitting requires the existing CUDA environment")
    if a.command == "evaluate" and (
        a.model_dir is None or min(a.warmup, a.repeats) < 1
    ):
        p.error("Evaluation requires a frozen model with warm-up and repeat counts")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Use the configured L40 Python environment")
    torch.set_num_threads(a.threads)
    {"fit": fit, "evaluate": assess, "check": check}[a.command](a, device)


if __name__ == "__main__":
    main()
