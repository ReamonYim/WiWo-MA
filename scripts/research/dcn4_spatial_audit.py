"""Decompose cert-15 on the original frozen kernel and independently verify LOS."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dcn2_fit import geometry, load_atlas
from dcn2_oracle import spectral_oracle
from dcn3_fit import group_data, read_checkpoint
from dcn3_mesh import Mesh, modal_mesh
from dcn4_city import OUT, V3, digest, read, write_json
from dcn_fit import metrics, rate, sq


CATEGORIES = ("los", "static_single", "static_multi", "actor")
ACTOR_PREFIX = "nwt_vehicle_"


def native_parts(path, offsets):
    fields = np.zeros((4, 40, 64, len(offsets)), dtype=np.complex128)
    labels = np.zeros((4, 40, 64), dtype=bool)
    for table in sorted(path.glob("paths-*.npz")):
        with np.load(table, allow_pickle=False) as f:
            names = json.loads(str(f["object_map_json"]))
            actor_ids = [int(k) for k, name in names.items() if name.startswith(ACTOR_PREFIX)]
            order = (f["interaction_types"] != 0).sum(1)
            category = np.where(np.isin(f["object_ids"], actor_ids).any(1), 3, np.minimum(order, 2))
            u, tx = f["user"], f["tx_port"]
            labels[category, u, tx] = True
            contribution = f["coefficient"][:, None] * np.exp(-2j * np.pi * f["delay_s"][:, None] * offsets)
            np.add.at(fields, (category, u, tx), contribution)
    return fields, labels


def physics_visibility(city, actor, atlas, state, packet):
    """Return exact open-segment blockage for all admitted frozen static legs."""
    coords, fractions, _ = packet[4]
    start = state["tx"][:, None, :, None]
    end = state["rx"][:, :, None, None]
    static = atlas.occupied & (atlas.kind == 0)
    valid = static & (~atlas.active | ((fractions > 1e-8) & (fractions < 1.-1e-8))).all(-1)
    previous = start
    for i in range(3):
        active = atlas.active[..., i]
        point = coords[..., i, :]
        normal = atlas.normal[..., i, :]
        step = normal * .00012
        on_mesh = city.blocked(point-step, point+step, active & valid)
        available = on_mesh & ~city.blocked(previous, point, active & valid)
        valid = valid & (~active | available)
        previous = torch.where(active[..., None], point, previous)
    valid = valid & ~city.blocked(previous, end, valid)
    return valid & ~actor[0]


def report(h, truth, group, labels):
    groups = [dict(group=group, arm=x) for x in ("control", "micro", "rotation", "joint")]
    result = metrics(h, truth, groups, 5e-7)
    native = rate(truth["H"], truth["H"]).sum(-1)
    deployed = rate(truth["H"], h).sum(-1)
    selected = int(rate(h, h).sum(-1).argmax())
    result.update(choice_regret_native=float(native.max()-native[selected]),
                  beam_regret=float(native[selected]-deployed[selected]),
                  known_native_los_count=int(labels[:, 0].sum()))
    return result


def span(kernel, target, prior):
    return spectral_oracle(kernel.to(torch.complex128), target.to(torch.complex128),
                           prior.to(torch.complex128), 1e-3)[0].to(torch.complex64)


@torch.inference_mode()
def audit(out):
    output = out / "cert15-audit.json"
    if output.exists():
        raise FileExistsError(output)
    dev = torch.device("cuda:0")
    ds = V3 / "dataset"
    manifest = read(ds / "manifest.json")
    ck_path = V3 / "model-learn"
    model, ck = read_checkpoint(ck_path, ds, dev)
    city = Mesh(out / "static-bvh.npz", dev)
    vehicle = Mesh(V3 / "actor-bvh.npz", dev)
    result = []
    for group in read(V3 / "plan.json")["groups"]:
        if group["fold"] not in {"pose", "region"}:
            continue
        label = group["group"]
        records = [
            V3/"native"/f"lane-{group['lane']}"/f"{label}-{arm}-{actor}"
            for actor in (0, 1) for arm in ("control", "micro", "rotation", "joint")
        ]
        item = next(x for x in manifest["groups"] if x["group"] == label)
        state, truth, offsets = group_data(ds, item, dev)
        raw = [native_parts(path, offsets) for path in records]
        parts = torch.as_tensor(np.stack([x[0] for x in raw]), device=dev, dtype=torch.complex64)
        support = torch.as_tensor(np.stack([x[1] for x in raw]), device=dev)
        torch.testing.assert_close(parts.sum(1), truth["H"], atol=2e-9, rtol=2e-4)
        for i, path in enumerate(records):
            physical = read(path/"physical-state.json")
            np.testing.assert_array_equal(state["rx"][i].cpu(), physical["rx_port_positions"])
            np.testing.assert_array_equal(state["tx"][i].cpu(), physical["tx_port_positions"])
        prior = ck["calibration"][group["site"]]
        bank = load_atlas(ds, manifest, group["site"], 22, offsets, dev)
        packet = geometry(bank, state)
        cert = modal_mesh(bank, state, packet, vehicle)
        (pred, actor, _), gate = model(bank, state, packet, prior, cert)
        k, gain, _, _, _, _ = packet
        degree = bank.active.sum(-1)
        static = bank.kind == 0
        weights = prior["center"] * static
        effective = weights * gate
        bands = torch.stack([
            (k * (effective * test)[..., None]).sum(-2)
            for test in (degree == 0, degree == 1, degree > 1)
        ] + [actor], dim=1)
        torch.testing.assert_close(bands.sum(1), pred, atol=1e-9, rtol=3e-5)
        certified = physics_visibility(city, cert, bank, state, packet)
        los_unit = k[..., 0, :] * certified[..., 0, None]
        static_unit = (k * (certified * weights)[..., None]).sum(-2)
        true = truth["H"]
        aggregate = bands[:, 1:3].sum(1)
        ref_static = parts[:, :3].sum(1)
        a = (aggregate.conj() * parts[:, 1:3].sum(1)).sum((1, 2, 3))
        scalar = a / sq(aggregate).sum((1, 2, 3)).clamp_min(1e-30)
        with_scaling = bands[:, 0] + aggregate * scalar[:, None, None, None] + actor
        stat_fit = span(k * static[..., None], true-actor, weights)
        all_fit = span(k * (static | ((bank.kind == 1) & cert[1]))[..., None], true, prior["center"])
        options = dict(A_v3=pred, B_target_los=pred-bands[:, 0]+parts[:, 0],
                       C_target_static_reflection_gain=with_scaling, D_cert_static_visibility=static_unit+actor,
                       E_target_actor=pred-actor+parts[:, 3], F_target_CFR_static_span=stat_fit+actor,
                       G_target_CFR_all_admitted_span=all_fit,
                       physical_LOS_only=los_unit, physical_LOS_replacement=pred-bands[:, 0]+los_unit,
                       physical_static_visibility_and_LOS=static_unit-
                       k[..., 0, :]*(certified[..., 0]*weights[..., 0])[..., None]+los_unit+actor)
        scores = {}
        for name, est in options.items():
            scores[name] = {
                side: report(est[s], {x: y[s] for x, y in truth.items()}, label, support[s])
                for side, s in (("without_actor", slice(4)), ("with_actor", slice(4, None)))
            }
        err = bands[4:] - parts[4:]
        flat = err.transpose(0, 1).reshape(4, -1)
        xterm = (flat.conj() @ flat.T).real * 2
        error = sq((pred-true)[4:]).sum((0, 3))
        E = float(sq(true[4:]).sum())
        link_error = (error/E).cpu().numpy()
        train_dist = torch.linalg.vector_norm(state["rx"][4:] - prior["reference"]["rx"], dim=-1)
        old_los = abs(prior["center"][..., 0]) > 1e-4
        legal_los = certified[4:, ..., 0]
        missed = support[4:, 0] & ~old_los
        raw_waves = parts[4:, 0]
        result.append(dict(group=label, relative_category_error_norm=(sq(err).sum((0, 2, 3, 4))/E).tolist(),
                           cross_terms=(xterm/E).tolist(), scores=scores,
                           native_category_power=(sq(parts[4:]).sum((0, 2, 3, 4))/E).tolist(),
                           dynamic_component_delta_power=float(sq(parts[5:, 3]-parts[4:5, 3]).sum()),
                           total_true_delta_power=float(sq(true[5:]-true[4:5]).sum()),
                           link_error_fraction=link_error, training_receiver_distance_m=train_dist.cpu().numpy(),
                           omitted_true_los_links=int(missed.sum()),
                           omitted_true_los_energy_fraction=float((sq(raw_waves)*missed[..., None]).sum()/E),
                           certified_los_missed_native=int((~legal_los&support[4:, 0]).sum()),
                           certified_los_added_vs_native=int((legal_los&~support[4:, 0]).sum()),
                           static_native_energy=float(sq(ref_static[4:]).sum()), physical_los_count=int(legal_los.sum())))
    write_json(output, dict(
        groups=result, checkpoint=digest(ck_path / "frozen.pt"), categories=list(CATEGORIES),
        information=dict(A="V3 only", B="Native target LOS complex field", C="Shared target static reflection gain",
                         D="Real mesh occlusion for existing static modes", E="Native target Actor complex field",
                         F="Fit frozen static coherent span with target CFR", G="Fit admitted frozen span with target CFR",
                         physical_LOS_replacement="Unit physical LOS on open segments, no target input"),
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    audit(p.parse_args().out)
