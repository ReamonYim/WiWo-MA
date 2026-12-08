"""Fit the local spatial and Actor coefficients and evaluate equal-input variants."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn2_device import pose
from dcn2_fit import geometry, load_atlas
from dcn3_fit import group_data, read_checkpoint
from dcn3_mesh import modal_mesh
from dcn4_actor import spectrum
from dcn4_actor_audit import reconstruct
from dcn4_city import OUT, V3, digest, read, write_json
from dcn4_dictionary import subset
from dcn4_field import ActorGain, Field
from dcn_fit import metrics, rate, sq, summarize, take


ARMS = ("control", "micro", "rotation", "joint")


def raw(out, record, d):
    file = out/"data"/record["filename"]
    assert digest(file)==record["sha256"]
    with np.load(file, allow_pickle=False) as a:
        x = pose(torch.as_tensor(a["packet"], device=d))
        y = {k:torch.as_tensor(a[k], device=d) for k in ("H", "actor_H", "first_actor", "los", "actor_mask")}
        return x, y, a["offsets"].copy()


def actor_rows(field, poses):
    g, length, cos, accept = field.actor_operands(poses)
    b, u, t, face = accept.nonzero().T
    sub = b, u, t, face
    return g[sub], length[sub], cos[sub], field.reflector.laws[field.variants[0][face]], b*40*64+u*64+t


def aggregate(head, values, field, frames):
    gn, delay, angle, law, index = values
    if head is not None:
        gn = head(gn, delay, angle, law)
    waves = spectrum(gn, delay, field.reflector.carrier, field.reflector.offsets)
    h = torch.zeros((frames*40*64, 64), dtype=torch.complex64, device=gn.device)
    return h.index_add(0, index, waves).reshape(frames, 40, 64, 64)


def train_spatial(rows, field, count):
    coords, terms = [], []
    by_case = sorted(rows, key=lambda r:r[0]["group"])
    for r, state, truth in by_case[:count]:
        x = take(state, slice(4))
        los, reflected = field.static.readout(x)
        reference = truth["H"][:4]-los
        denom = sq(reflected).sum((0, 3))
        # Complex correction to the observable reflected sum. The floor
        # regularizes dark links towards their original gauge.
        gain = 1.+(reflected.conj()*(reference-reflected)).sum((0, 3))/(denom+3e-9)
        gain = gain*torch.minimum(torch.ones_like(denom), 2./gain.abs().clamp_min(1e-12))
        coords.append(x["rx"][0])
        terms.append(gain)
    return torch.cat(coords), torch.cat(terms)


def fit(out, epochs=30, budget=32):
    folder = out/"fit"
    folder.mkdir(exist_ok=True)
    if (folder/"field.pt").exists():
        raise FileExistsError(folder/"field.pt")
    torch.manual_seed(64042)
    d = torch.device("cuda:0")
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    fs, pairs, site_rows = {}, [], {}
    train = [r for r in read(out/"data/manifest.json")["groups"] if r["fold"]=="train"]
    for r in train:
        site = r["site"]
        if site not in fs:
            fs[site] = Field(out, site, d, False, budget=budget)
            site_rows[site] = []
        x, y, _ = raw(out, r, d)
        site_rows[site].append((r, x, y))
        field = fs[site]
        if len(field.variants[0]) == 0:
            continue
        with torch.no_grad():
            rays = actor_rows(field, take(x, slice(4, None)))
            truth = y["first_actor"][4:]
            if len(rays[-1])>0 and float(sq(truth).sum())>1e-10:
                ref = aggregate(None, rays, field, 4)
                pairs.append((r["group"], rays, truth, ref))
    if not pairs:
        raise ValueError("No train-only one-bounce signal was admitted")
    with torch.no_grad():
        scales = {key:{str(k):train_spatial(records, fs[key], k) for k in (1, 2, 3)}
                  for key, records in site_rows.items()}
    timings = []
    scores = {}
    trained = {}
    for name, weight in (("raw", 0.), ("cert", .25)):
        net = ActorGain().to(d)
        opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.001)
        fs0 = next(iter(fs.values()))
        hist = []
        for epoch in range(epochs):
            warm = perf_counter()
            points = []
            for i in torch.randperm(len(pairs), generator=torch.Generator().manual_seed(64042+epoch)).tolist():
                _, rays, target, ref = pairs[i]
                y = aggregate(net, rays, fs0, 4)
                e = y-target
                delta = e[1:]-e[:1]
                true_delta = target[1:]-target[:1]
                loss = (sq(e).sum()/sq(target).sum().clamp_min(1e-8)
                        + .25*sq(delta).sum()/sq(true_delta).sum().clamp_min(5e-7)
                        + weight*sq(y-ref).sum()/sq(ref).sum().clamp_min(1e-9))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                points.append(float(loss.detach()))
            hist.append(dict(epoch=epoch+1, loss=float(np.mean(points)), seconds=perf_counter()-warm))
        trained[name] = net.state_dict()
        scores[name] = hist
        timings.append(sum(x["seconds"] for x in hist))
    path = folder/"field.pt"
    torch.save(dict(models=trained, scales=scales, budget=budget, groups=[r["group"] for r in train],
                    geometry_sha=digest(out/"actor-dictionary.json")), path)
    write_json(folder/"fit.json", dict(checkpoint=digest(path), groups=[r["group"] for r in train],
        first_actor_training_groups=[p[0] for p in pairs], fit_s=perf_counter()-start,
        phase_adjustment_budget=.30, params=sum(x.numel() for x in net.parameters()),
        torch=str(torch.__version__), device=torch.cuda.get_device_name(), training=scores,
        cuda_training_seconds=timings, max_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(), seed=64042, epochs=epochs))


def targets(p, labels, h, actor, name):
    bands = {}
    for section, sl in (("off", slice(4)), ("on", slice(4, None))):
        y = {k: v[sl] for k, v in labels.items()}
        out = metrics(h[sl], y, [dict(group=name, arm=a) for a in ARMS], 5e-7)
        quality = rate(h[sl], h[sl]).sum(-1)
        observed = rate(y["H"], y["H"]).sum(-1)
        deployed = rate(y["H"], h[sl]).sum(-1)
        selected = quality.argmax()
        out.update(raw_native=observed.tolist(), raw_proxy=quality.tolist(), raw_deployed=deployed.tolist(),
                   top2=bool((quality.topk(2).indices == observed.argmax()).any()),
                   action_regret=float(observed.max()-observed[selected]),
                   selected_beam_regret=float(observed[selected]-deployed[selected]))
        if section == "on":
            physics_error = h[sl]-y["H"]
            ea, eb = physics_error[:1], physics_error[1:]
            dz = eb-ea
            e_a = sq(ea).sum().expand_as(torch.sum(sq(eb), (1, 2, 3)))
            e_b = sq(eb).sum((1, 2, 3))
            cross = (ea.conj()*eb).real.sum((1, 2, 3))
            true_delta = y["H"][1:]-y["H"][:1]
            pred_delta = h[sl][1:]-h[sl][:1]
            denom = (sq(true_delta).sum((1, 2, 3))*sq(pred_delta).sum((1, 2, 3))).sqrt().clamp_min(1e-30)
            out["error_action"] = dict(control_absolute=e_a.tolist(), action_absolute=e_b.tolist(),
                residual_coherence=(cross/(e_a*e_b).sqrt().clamp_min(1e-30)).tolist(),
                absolute_delta=sq(dz).sum((1, 2, 3)).tolist(),
                delta_complex_correlation=((true_delta.conj()*pred_delta).sum((1, 2, 3)).abs()/denom).tolist(),
                on_off_delta_NMSE=float(sq((h[4:]-h[:4])-(labels["H"][4:]-labels["H"][:4])).sum()
                                          /sq(labels["H"][4:]-labels["H"][:4]).sum().clamp_min(1e-30)))
            candidate = sq(actor[4:]).mean(-1)>1e-17
            native_power = sq(y["first_actor"]).mean(-1)
            desired = native_power>1e-17
            total = native_power.sum().clamp_min(1e-30)
            out["actor"] = dict(native_energy_recall=float((native_power*candidate).sum()/total),
                              links_predicted=int(candidate.sum()), links_native=int(desired.sum()),
                              extra_links_vs_native=int((candidate&~desired).sum()),
                              extra_energy_vs_native=float((sq(actor[4:]).mean(-1)*~desired).sum()),
                              native_first_field_NMSE=float(sq(actor[4:]-y["first_actor"]).mean(-1).sum()/total)
                              if bool(desired.any()) else None)
            if p is not None:
                cert_power = sq(p).mean(-1)
                legal = cert_power>1e-17
                energy = cert_power.sum()
                out["actor"]["certified_energy_recall"] = float((cert_power*candidate).sum()/energy) if bool(legal.any()) else None
                out["actor"]["certified_field_NMSE"] = float(sq(actor[4:]-p).mean(-1).sum()/energy) if bool(legal.any()) else None
                out["actor"]["extra_links_vs_cert"] = int((candidate&~legal).sum())
        bands[section] = out
    return bands


@torch.inference_mode()
def evaluate(out):
    folder = out/"evaluation"
    folder.mkdir(exist_ok=True)
    final = folder/"results.json"
    if final.exists():
        raise FileExistsError(final)
    d = torch.device("cuda:0")
    trained_path = out/"fit"/"field.pt"
    assert digest(trained_path)==read(out/"fit"/"fit.json")["checkpoint"]
    ck = torch.load(trained_path, weights_only=True, map_location=d)
    assert ck["geometry_sha"]==digest(out/"actor-dictionary.json")
    fields = {}
    ds = V3/"dataset"
    legacy_meta = read(ds/"manifest.json")
    old_method = {}
    for key in ("learn", "mesh"):
        old_method[key] = read_checkpoint(V3/f"model-{key}", ds, d)
    hold = [r for r in read(out/"data/manifest.json")["groups"] if r["fold"] in ("pose", "region")]
    extra = [r for r in legacy_meta["groups"] if r["group"]=="cert-15"]
    result = []
    for r in [*hold, *extra]:
        label = r["group"]
        cache = folder/f"{label}.json"
        if cache.exists():
            result.append(read(cache))
            continue
        old = label.startswith("cert-")
        x, y, f = group_data(ds, r, d) if old else raw(out, r, d)
        site = r["site"]
        if site not in fields:
            fields[site] = Field(out, site, d, False, budget=ck["budget"])
        field = fields[site]
        if old:
            with np.load(out/"actor-audit"/f"{label}.npz", allow_pickle=False) as a:
                oracle = torch.as_tensor(a["first"], dtype=torch.complex64, device=d)
            cert_report = read(out/"actor-audit"/f"{label}.json")["exhaustively_certified"]
        else:
            oracle_list, cert_report = [], []
            for i in range(4, 8):
                j, _, p = reconstruct(field.reflector, read(out/"actor-faces.json")["layout"],
                                      Path(r["paths"][i]), take(x, slice(i, i+1)))
                oracle_list.append(p)
                cert_report.append(j)
            oracle = torch.as_tensor(np.stack(oracle_list), dtype=torch.complex64, device=d)
        options = {}
        atlas = load_atlas(ds, legacy_meta, site, 22, f, d)
        g = geometry(atlas, x)
        modal = modal_mesh(atlas, x, g, field.reflector.self_mesh)
        for k, (legacy, bindings) in old_method.items():
            h, actor, _ = legacy(atlas, x, g, bindings["calibration"][site], modal)[0]
            options[f"v3_{k}"] = h, actor
        los, static = field.static.readout(x)
        zero = torch.zeros_like(static)
        options["position_bound_static"] = los+static, zero
        physical_los, physical_reflect = field.static.readout(x, exact_static=True)
        options["certified_static"] = physical_los+physical_reflect, zero
        for k in (1, 2, 3):
            field.scales = ck["scales"][site][str(k)]
            from dcn4_field import interpolate
            calibrated = static*interpolate(x["rx"], *field.scales)[..., None]
            options[f"spatial_{k*4:02d}"] = los+calibrated, zero
        mode_basis = read(out/"actor-dictionary.json")
        for variant, count in (("old", 32), ("expanded", 16), ("expanded", 32), ("expanded", 64)):
            field.variants = subset(mode_basis, variant, site, count, field.reflector, d)
            first = field.actor(x)
            options[f"actor_{variant}_{count}"] = los+static+first, first
        field.variants = subset(mode_basis, "expanded", site, ck["budget"], field.reflector, d)
        options["v4"] = field(x)
        for k, coeff in ck["models"].items():
            field.gains = ActorGain().to(d)
            field.gains.load_state_dict(coeff)
            options[f"neural_{k}"] = field(x)
        field.gains = None
        exact_prior = torch.cat((torch.zeros_like(oracle), oracle))
        options["physical_actor_oracle"] = los+calibrated+exact_prior, exact_prior
        field.scales = None
        seen = {}
        for name, (h, first) in options.items():
            seen[name] = targets(oracle, y, h, first, label)
        np.savez_compressed(folder/f"{label}-predictions.npz",
                            **{k:v[0].cpu().numpy() for k, v in options.items()})
        row = dict(group=label, fold=r["fold"], site=site, variants=seen, independent_actor=cert_report)
        write_json(cache, row)
        result.append(row)
        print(label, {k:round(v["on"]["CSI_global"], 5) for k,v in seen.items()}, flush=True)
    write_json(final, dict(results=result, checkpoint_sha256=digest(trained_path),
                           scope="Spatial fit and learned Actor gain use only 12 new train events. Geometry dictionary also contains geometry-only historical train poses.",
                           comparison="physical_actor_oracle uses exhaustive current endpoint geometry offline and is excluded from runtime."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("fit", "eval"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.op=="fit":
        fit(args.out, args.epochs)
    else:
        evaluate(args.out)
