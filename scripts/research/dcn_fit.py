"""Fit/evaluate a scene-resident Full64 field on grouped native observations."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn_field import Atlas, POSE, SceneField, compose, features

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/neural_wireless_environment_v1"
MODELS = ("modal", "idw", "coordinate", "multiscale", "frozen_phase", "physical",
          "physical_no_delta", "physical_no_support", "additive", "static_only")


def sha(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def dump(path, obj):
    out = path.with_suffix(".tmp")
    out.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    out.replace(path)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def take(state, index):
    return {k: v[index] for k, v in state.items()}


def load(pack, device, folds, train_groups=None):
    manifest = json.loads((pack / "manifest.json").read_text())
    if sha(pack / "atlas.npz") != manifest["atlas_sha256"]:
        raise ValueError("Atlas does not match frozen manifest")
    selected = [x for x in manifest["records"] if x["split"] in folds]
    if train_groups is not None:
        groups = sorted({x["group"] for x in selected if x["split"] == "train"})[:train_groups]
        selected = [x for x in selected if x["split"] != "train" or x["group"] in groups]
    with np.load(pack / "atlas.npz", allow_pickle=False) as f:
        arrays = dict(f)
    frames = []
    for row in selected:
        path = pack / row["name"]
        assert sha(path) == row["packed_sha256"]
        with np.load(path, allow_pickle=False) as f:
            frames.append(dict(f))
    offsets = frames[0]["offsets"]
    assert offsets.shape == (64,)
    assert all(np.array_equal(row["offsets"], offsets) for row in frames)
    atlas = Atlas(arrays, manifest["carrier_hz"], offsets).to(device)
    state = {k: torch.as_tensor(np.stack([row[k] for row in frames]), device=device) for k in POSE}
    obs = {k: torch.as_tensor(np.stack([row[k] for row in frames]), device=device)
           for k in ("H", "actor_H", "actor_mask", "los")}
    modal = [row["modal"] for row in frames if "modal" in row]
    if modal:
        obs["modal"] = torch.as_tensor(np.stack(modal), device=device)
    return atlas, state, obs, selected, manifest


def pack_physical(atlas, state, *, interaction=True, anchor_length=None):
    kernel, gain, length, blocked = atlas.kernel(state, interaction, anchor_length)
    return kernel.to(torch.complex64), gain.to(torch.complex64), length, blocked


def calibrate(atlas, state, obs):
    kernel, gain, length, blocked = pack_physical(atlas, state)
    demod = obs["modal"]
    denom = gain.abs().square().sum(0)
    center = (gain.conj() * demod).sum(0) / denom.clamp_min(1e-22)
    ratio = (gain.conj() * demod) / gain.abs().square().clamp_min(1e-22)
    ratio = torch.where(gain.abs() > 1e-10, ratio, center)
    amplitude = (ratio.abs().square().mean(0)).sqrt().clamp_max(20.)
    amplitude = torch.where(atlas.occupied, amplitude, 0.)
    scale = obs["H"].abs().square().mean((0, 3)).sqrt().clamp_min(3e-7)
    return dict(center=center, modal_scale=amplitude, csi_scale=scale,
                reference=take(state, slice(0, 1)), reference_length=length[:1],
                relative=state, ratios=ratio, known=obs["modal"].abs().amax(0) > 1e-10)


def idw(calibration, state):
    train = calibration["relative"]
    tx_sq = (state["tx"][:, None] - train["tx"]).square().sum(-1)
    rx_sq = (state["rx"][:, None] - train["rx"]).square().sum(-1)
    rot_sq = (state["tx_r"][:, None] - train["tx_r"]).square().sum((-1, -2))
    obj_sq = (state["actor_c"][:, None] - train["actor_c"]).square().sum(-1)
    r = (tx_sq[:, :, None] + rx_sq[..., None] + .04 * rot_sq[:, :, None]
         + .00005 * obj_sq[:, :, None, None])
    w = 1. / (r + 2.5e-7)
    w = (w / w.sum(1, keepdim=True)).float()
    return (w[..., None] * calibration["ratios"]).sum(1)


def prepare(atlas, state, calibration, kind, dynamic):
    direct = kind in ("coordinate", "multiscale")
    kernel = None
    blocked = None
    if not direct:
        kernel, _, _, blocked = pack_physical(
            atlas, state, interaction=kind != "additive",
            anchor_length=calibration["reference_length"] if kind == "frozen_phase" else None)
        if kind == "static_only":
            kernel.mul_((atlas.kind == 0)[..., None])
    x = None
    if kind not in ("modal", "idw"):
        x = features(state, calibration["reference"], blocked, kind != "coordinate", dynamic)
    return kernel, x


def predict(model, kernel, x, cal, kind):
    if kind == "modal":
        return compose(kernel, cal["center"]), None
    if model.direct:
        return model(x) * cal["csi_scale"][..., None], None
    coefficient = cal["center"] + cal["modal_scale"] * model(x)
    return compose(kernel, coefficient), coefficient


def forecast(atlas, model, state, cal, kind, dynamic):
    kernel, x = prepare(atlas, state, cal, kind, dynamic)
    if kind == "idw":
        return compose(kernel, idw(cal, state)), None
    return predict(model, kernel, x, cal, kind)


def sq(value):
    return value.real.square() + value.imag.square()


def errors(pred, actual, dims=(1, 2, 3)):
    return sq(pred - actual).sum(dims) / sq(actual).sum(dims).clamp_min(1e-30)


def delta(x):
    return (x[:, 1:] - x[:, :1]).flatten(0, 1)


def rate(actual, beam):
    actual, beam = actual.movedim(-1, 1), beam.movedim(-1, 1)
    weight = beam.conj() / torch.linalg.vector_norm(beam, dim=-1, keepdim=True).clamp_min(1e-15)
    cov = (actual @ weight.transpose(-1, -2)).abs().square() / actual.shape[-2]
    gain = cov.diagonal(dim1=-2, dim2=-1)
    return torch.log2(1. + gain / ((cov.sum(-1) - gain).clamp_min(0.) + 1e-8)).mean(1)


def loss_fn(pred, h, weight_delta, use_support, train_floor):
    size = h.shape[0]
    loss = errors(pred, h).mean()
    diff = delta(pred.reshape(size // 4, 4, *pred.shape[1:]))
    target = delta(h.reshape(size // 4, 4, *h.shape[1:]))
    denominator = sq(target).sum((1, 2, 3)).clamp_min(train_floor)
    if weight_delta:
        loss = loss + weight_delta * (sq(diff - target).sum((1, 2, 3)) / denominator).mean()
    if use_support:
        power = sq(h).mean(-1)
        cutoff = power.amax((1, 2), keepdim=True) * 1e-5
        weak = power <= cutoff
        loss = loss + .04 * ((weak * sq(pred).mean(-1)).sum((1, 2)) /
                             power.sum((1, 2)).clamp_min(1e-25)).mean()
    return loss


def summarize(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    q = np.quantile(values, [.5, .90, .95, .99])
    return dict(mean=float(np.mean(values)), median=float(q[0]), p90=float(q[1]),
                p95=float(q[2]), p99=float(q[3]), min=float(np.min(values)), max=float(np.max(values)))


def metrics(pred, obs, records, floor, actor_pred=None):
    h = obs["H"]
    power = sq(h).mean(-1)
    x = pred * h.conj()
    valid = h.abs() > h.abs().amax((1, 2, 3), keepdim=True) * 1e-4
    phase = x[valid].angle().abs().rad2deg()
    dp = delta(pred.reshape(-1, 4, *pred.shape[1:]))
    dh = delta(h.reshape(-1, 4, *h.shape[1:]))
    csi = errors(pred, h)
    dif = errors(dp, dh)
    de = sq(dh).sum((1, 2, 3))
    derror = sq(dp - dh).sum((1, 2, 3))
    v = dh.abs() > dh.abs().amax((1, 2, 3), keepdim=True) * 1e-4
    true_rate = rate(h, h).sum(-1)
    achieved = rate(h, pred)
    guessed_rate = rate(pred, pred).sum(-1)
    deployed_rate = achieved.sum(-1)
    group_h = true_rate.reshape(-1, 4)
    group_pred = guessed_rate.reshape(-1, 4)
    choices = group_pred.argmax(1)
    best = group_h.max(1).values
    chosen = group_h.gather(1, choices[:, None])[:, 0]
    left, right = torch.triu_indices(4, 4, 1, device=h.device)
    native_diff = group_h[:, left] - group_h[:, right]
    proxy_diff = group_pred[:, left] - group_pred[:, right]
    sign_product = native_diff.sign() * proxy_diff.sign()
    strict = native_diff.abs() > 1e-6
    r1 = group_h.argsort(1).argsort(1).float()
    r2 = group_pred.argsort(1).argsort(1).float()
    spearman = 1 - (r1-r2).square().sum(-1) / 10.
    weak = power <= power.amax((1, 2), keepdim=True) * 1e-5
    true_error = sq(pred - h).sum(0)
    true_power = sq(h).sum(0)
    obj = dict(
        CSI_global=float(true_error.sum()/true_power.sum()), CSI_NMSE=summarize(csi),
        phase_deg=summarize(phase) if len(phase) else None,
        delta_NMSE=summarize(dif), delta_energy=summarize(de), delta_abs_error=summarize(derror),
        low_delta_actions=int((de < floor).sum()),
        low_delta_NMSE=summarize(dif[de < floor]) if (de < floor).any() else None,
        other_delta_NMSE=summarize(dif[de >= floor]) if (de >= floor).any() else None,
        delta_phase_deg=summarize((dp[v] * dh[v].conj()).angle().abs().rad2deg()) if v.any() else None,
        correlation=summarize(x.sum((1, 2, 3)).abs() /
                              (sq(pred).sum((1, 2, 3))*sq(h).sum((1, 2, 3))).sqrt().clamp_min(1e-30)),
        by_UE=(true_error.sum((1, 2)) / true_power.sum((1, 2)).clamp_min(1e-30)).tolist(),
        by_panel=(true_error.reshape(40, 16, 4, 64).sum((0, 2, 3)) /
                  true_power.reshape(40, 16, 4, 64).sum((0, 2, 3)).clamp_min(1e-30)).tolist(),
        weak_predicted_energy=float((weak * sq(pred).mean(-1)).sum()),
        weak_reference_energy=float((weak * power).sum()), weak_links=int(weak.sum()),
        true_sumrate=summarize(true_rate), own_sumrate=summarize(guessed_rate),
        deployed_sumrate=summarize(deployed_rate), deployed_minrate=summarize(achieved.min(-1).values),
        MRT_regret=summarize(true_rate - deployed_rate), choice_regret=summarize(best - chosen),
        spearman=summarize(spearman),
        kendall_without_ties=float(sign_product[strict].mean()) if strict.any() else None,
        pairwise=float((sign_product[strict] > 0).float().mean()) if strict.any() else None,
        top1=float(((best - chosen).abs() <= 1e-6).float().mean()),
        cases=[dict(group=r["group"], arm=r["arm"], csi_nmse=float(n), deployed_sumrate=float(rate_))
               for r, n, rate_ in zip(records, csi, deployed_rate, strict=True)],
        pairs=[dict(group=r["group"], arm=r["arm"], energy=float(e),
                    abs_error=float(a), delta_nmse=float(q))
               for r, e, a, q in zip((r for r in records if r["arm"] != "control"), de, derror, dif, strict=True)],
    )
    if actor_pred is not None:
        reference = obs["actor_mask"]
        power_a = sq(actor_pred).mean(-1)
        threshold = 1e-18
        proposed = power_a > threshold
        hit = proposed & reference
        raw_energy = sq(obs["actor_H"]).sum(-1)
        states = reference.reshape(-1, 4, *reference.shape[1:])
        active = proposed.reshape_as(states)
        event = {}
        for key, true, pred in (
            ("birth", states[:, 1:] & ~states[:, :1], active[:, 1:] & ~active[:, :1]),
            ("death", ~states[:, 1:] & states[:, :1], ~active[:, 1:] & active[:, :1]),
        ):
            tp = (true & pred).sum()
            count, selected = int(true.sum()), int(pred.sum())
            event[key] = dict(reference=count, proposed=selected, true_positive=int(tp),
                              f1=float(2 * tp / (count + selected)) if count + selected else None)
        obj["actor_field"] = dict(link_recall=float(hit.sum()/reference.sum().clamp_min(1)),
                                  precision=float(hit.sum()/proposed.sum().clamp_min(1)),
                                  coherent_energy_link_recall=float(raw_energy[hit].sum()/raw_energy.sum().clamp_min(1e-30)),
                                  field_NMSE=summarize(errors(actor_pred, obs["actor_H"])), events=event,
                                  energy_threshold=threshold)
    return obj


def precision_report(device):
    if device.type != "cuda":
        return dict(device=str(device))
    return dict(device=torch.cuda.get_device_name(device), torch=torch.__version__, CUDA=torch.version.cuda,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device))


def actor_component(atlas, model, state, cal, kind, dynamic):
    if not dynamic or kind in ("coordinate", "multiscale", "static_only"):
        return None
    kernel, x = prepare(atlas, state, cal, kind, dynamic)
    kernel = kernel * (atlas.kind != 0)[..., None]
    if kind == "idw":
        return compose(kernel, idw(cal, state))
    return predict(model, kernel, x, cal, kind)[0]


def fit(a, device):
    started = perf_counter()
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = dict(pack=sha(a.pack / "manifest.json"), seed=a.seed, epochs=a.epochs,
                    width=a.width, kind=a.kind, groups=a.groups,
                    field_source=sha(Path(__file__).with_name("dcn_field.py")),
                    training_source=sha(Path(__file__)))
    atlas, state, obs, rows, info = load(a.pack, device, ("train", "validation"), a.groups)
    n = sum(r["split"] == "train" for r in rows)
    assert n and n % 4 == 0
    train, val = take(state, slice(n)), take(state, slice(n, None))
    labels = {k: v[:n] for k, v in obs.items()}
    ref = {k: v[n:] for k, v in obs.items() if k != "modal"}
    d = delta(labels["H"].reshape(-1, 4, 40, 64, 64))
    floor = float(torch.quantile(sq(d).sum((1, 2, 3)), .10).clamp_min(1e-15))
    dynamic = info["cohort"] == "dynamic"
    cal = calibrate(atlas, train, labels)
    model = None
    history = []
    initial = perf_counter() - started
    if a.kind not in ("modal", "idw"):
        kernel, x = prepare(atlas, train, cal, a.kind, dynamic)
        val_kernel, val_x = prepare(atlas, val, cal, a.kind, dynamic)
        direct = a.kind in ("coordinate", "multiscale")
        model = SceneField(a.width, x.shape[-1], 64 if direct else atlas.kind.shape[-1], direct).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        best = None
        path = a.out / "resume.pt"
        if path.exists():
            restore = torch.load(path, map_location=device, weights_only=True)
            if restore["protocol"] != protocol:
                raise ValueError("Resume checkpoint protocol changed")
            model.load_state_dict(restore["model"])
            opt.load_state_dict(restore["optimizer"])
            best, history = restore["best"], restore["history"]
        for epoch in range(len(history), a.epochs):
            sync(device)
            mark = perf_counter()
            order = torch.randperm(n // 4, generator=torch.Generator().manual_seed(a.seed + epoch)).tolist()
            values = []
            for g in order:
                batch = slice(g * 4, g * 4 + 4)
                pred, _ = predict(model, None if direct else kernel[batch], x[batch], cal, a.kind)
                loss = loss_fn(pred, labels["H"][batch], 0. if a.kind == "physical_no_delta" else .35,
                               a.kind != "physical_no_support", floor)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
                values.append(float(loss.detach()))
            with torch.no_grad():
                pred, _ = predict(model, val_kernel, val_x, cal, a.kind)
                score = float(loss_fn(pred, ref["H"], .35, True, floor))
            sync(device)
            line = dict(epoch=epoch + 1, loss=float(np.mean(values)), validation=score, seconds=perf_counter()-mark)
            history.append(line)
            if best is None or score < best["score"]:
                best = dict(score=score, epoch=epoch + 1, params={k:v.detach().clone() for k,v in model.state_dict().items()})
            if (epoch + 1) % 5 == 0 or epoch + 1 == a.epochs:
                temporary = a.out / "resume.tmp"
                torch.save(dict(protocol=protocol, history=history, best=best, model=model.state_dict(),
                                optimizer=opt.state_dict()), temporary)
                temporary.replace(path)
                print(a.kind, line, flush=True)
        model.load_state_dict(best["params"])
    with torch.no_grad():
        subsets = {}
        for name, inputs, target, meta in (("train", train, labels, rows[:n]), ("validation", val, ref, rows[n:])):
            prediction, _ = forecast(atlas, model, inputs, cal, a.kind, dynamic)
            recon_actor = actor_component(atlas, model, inputs, cal, a.kind, dynamic)
            subsets[name] = metrics(prediction, target, meta, floor, recon_actor)
    save = dict(protocol=protocol, floor=floor, cal=cal, dynamic=dynamic, offsets=atlas.offsets,
                input_size=None if model is None else x.shape[-1], model=None if model is None else model.state_dict())
    output = a.out / "checkpoint.pt"
    temporary = a.out / "checkpoint.tmp"
    torch.save(save, temporary)
    temporary.replace(output)
    dump(a.out / "results.json", dict(model=a.kind, protocol=protocol, initialization_s=initial,
                                     wall_s=perf_counter()-started, measures=subsets, history=history,
                                     checkpoint_sha256=sha(output),
                                     parameters=sum(x.numel() for x in model.parameters()) if model else 0,
                                     resources=precision_report(device)))


def runtime_load(pack, check, device):
    manifest = json.loads((pack / "manifest.json").read_text())
    stored = torch.load(check, weights_only=True, map_location=device)
    assert stored["protocol"]["pack"] == sha(pack / "manifest.json")
    assert stored["protocol"]["field_source"] == sha(Path(__file__).with_name("dcn_field.py"))
    assert sha(pack / "atlas.npz") == manifest["atlas_sha256"]
    with np.load(pack / "atlas.npz", allow_pickle=False) as f:
        atlas = Atlas(dict(f), manifest["carrier_hz"], stored["offsets"]).to(device)
    model = None
    kind = stored["protocol"]["kind"]
    if stored["model"] is not None:
        direct = kind in ("coordinate", "multiscale")
        model = SceneField(stored["protocol"]["width"], stored["input_size"], 64 if direct else atlas.kind.shape[-1],
                           direct).to(device)
        model.load_state_dict(stored["model"])
        model.eval()
    return atlas, model, stored


def retrieve(pack, check, device, folds):
    _, state, obs, rows, manifest = load(pack, device, folds)
    atlas, model, stored = runtime_load(pack, check, device)
    return atlas, model, state, obs, rows, manifest, stored


@torch.no_grad()
def assess(a, device):
    if a.out.exists():
        raise FileExistsError(a.out)
    atlas, model, state, obs, rows, _, stored = retrieve(a.pack, a.checkpoint, device, (a.fold,))
    kind = stored["protocol"]["kind"]
    h, _ = forecast(atlas, model, state, stored["cal"], kind, stored["dynamic"])
    actors = actor_component(atlas, model, state, stored["cal"], kind, stored["dynamic"])
    dump(a.out, dict(checkpoint_sha256=sha(a.checkpoint), fold=a.fold,
                     metrics=metrics(h, obs, rows, stored["floor"], actors)))


@torch.no_grad()
def latency(a, device):
    if a.out.exists():
        raise FileExistsError(a.out)
    atlas, model, state, _, _, _, stored = retrieve(a.pack, a.checkpoint, device, ("validation",))
    kind = stored["protocol"]["kind"]
    result = {}
    for count in (1, 8, 32, 128):
        # Distinct continuous positions, never replay precomputed CSI.
        indices = torch.arange(count, device=device) % len(state["tx"])
        bank = take(state, indices)
        bank["tx"][:, :, 0] += torch.linspace(-.003, .003, count, device=device)[:, None]
        host = {k: v.cpu() for k, v in bank.items()}
        for flavor in ("resident", "host_roundtrip"):
            samples = []
            for repeat in range(a.repeats + 3):
                sync(device)
                t = perf_counter()
                inputs = bank if flavor == "resident" else {k:v.to(device) for k,v in host.items()}
                pred = torch.cat([forecast(atlas, model, take(inputs, slice(j,j+8)), stored["cal"],
                                           kind, stored["dynamic"])[0] for j in range(0, count, 8)])
                if flavor == "host_roundtrip":
                    pred = pred.cpu()
                sync(device)
                dt = perf_counter()-t
                assert pred.shape == (count, 40, 64, 64) and torch.isfinite(pred).all()
                if repeat >= 3:
                    samples.append(dt)
            result.setdefault(str(count), {})[flavor] = dict(seconds=summarize(samples),
                                                              full64_per_s=count/float(np.median(samples)))
    dump(a.out, dict(protocol=stored["protocol"], warmups=3, repeats=a.repeats, measurements=result,
                     resources=precision_report(device)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "assess", "latency"))
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kind", choices=MODELS, default="physical")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fold", default="region")
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.empty((), device=device)
        torch.cuda.reset_peak_memory_stats(device)
    {"fit":fit, "assess":assess, "latency":latency}[args.command](args, device)


if __name__ == "__main__":
    main()
