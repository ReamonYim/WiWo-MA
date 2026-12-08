"""Evaluate PNWO on frozen development groups and matched higher-budget references."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from nwt_accel_pipeline import atomic_json, digest
from nwt_accelerated import read
from nwt_native_results import evaluate_actions
from nwt_production import RUN_ROOT
from nwt_proposal_eval import direct_features
from pnwo_geometry import read_groups
from wiwo_ma.neural_sim.model import Network
from wiwo_ma.neural_sim_v2.train import percentiles


def energy_ratio(residual, ref):
    return float(np.vdot(residual, residual).real / max(np.vdot(ref, ref).real, 1e-30))


def score(tags, h, predictions, noise_floor):
    channels = {tag: arr[:, None] for tag, arr in zip(tags, h, strict=True)}
    return {
        name: evaluate_actions(
            channels,
            {tag: v[:, None] for tag, v in zip(tags, arr, strict=True)},
            noise_floor,
        )
        for name, arr in predictions.items()
    }


def aggregate(groups):
    all_modes = defaultdict(list)
    for result in groups.values():
        for method, metrics in result.items():
            all_modes[method].append(metrics)
    output = {}
    for method, rows in all_modes.items():
        actions = [a for group in rows for a in group["actions"].values()]
        output[method] = dict(
            CSI_NMSE=percentiles([a["nmse"] for a in actions]),
            delta_NMSE=percentiles(
                [a["delta_nmse"] for a in actions if a["delta_nmse"] is not None]
            ),
            phase_p95_rad=percentiles(
                [v["phase_rad"]["p95"] for v in actions if v["phase_rad"].get("n")]
            ),
            action_phase_p95_rad=percentiles(
                [
                    v["action_phase_rad"]["p95"]
                    for v in actions
                    if v["action_phase_rad"].get("n")
                ]
            ),
            native_regret=percentiles([r["regret_bits_per_s_Hz"] for r in rows]),
            top1_count=sum(r["top1_within_tolerance"] for r in rows),
            groups=len(rows),
            pairwise=percentiles(
                [
                    r["pairwise_preference"]["mean"]
                    for r in rows
                    if r["pairwise_preference"].get("n")
                ]
            ),
        )
    return output


def fixed_direct(study, manifest):
    accelerated = study.parent
    report = read(accelerated / "full64-l40-gpu0-finish/result.json")
    model_run = accelerated / "full64-l40-gpu0"
    cache = model_run / "direct-train.npz"
    protocol = read(model_run / "protocol.json")
    if any(protocol["folds"][k] != v for k, v in manifest["splits"].items()):
        raise ValueError("Direct checkpoints use a different release")
    if digest(cache) != read(model_run / "cache-receipts.json")[cache.name]:
        raise ValueError("Direct calibration cache SHA mismatch")
    with np.load(cache, allow_pickle=False) as data:
        calibration = float(data["amplitude_scale"])
    models = {}
    receipts = {}
    for kind, width in (("direct_100k", 304), ("direct_1m", 984)):
        proof = report["checkpoints"][kind]
        weights = model_run / f"direct-{kind.split('_')[1]}" / "weights.npz"
        if digest(weights) != proof["sha256"]:
            raise ValueError("Direct weight SHA mismatch")
        with np.load(weights, allow_pickle=False) as f:
            net = Network([f["param0"].shape[0], width, width, f["param5"].size], 1337)
            for i, array in enumerate(net.parameters):
                array[:] = f[f"param{i}"]
            models[kind] = (net, f["mean"], f["scale"])
        receipts[kind] = proof["sha256"]
    return calibration, models, receipts


def direct_predictions(states, shape, model):
    calibration, models, _ = model
    x = np.stack([direct_features(state) for state in states])
    features = x.reshape(-1, x.shape[-1])
    result = {}
    for k, (net, center, scale) in models.items():
        output = net.forward((features - center) / scale)[0]
        size = shape[-1]
        result[k] = (calibration * (output[:, :size] + 1j * output[:, size:])).reshape(
            shape
        )
    return result


def support_coverage(path, carrier):
    """Count apertures capable of receiving and re-emitting the control field."""
    with np.load(path, allow_pickle=False) as data:
        p, n = data["p"], data["frame"][..., 2]
        actor = data["actor_nodes"]
        tx = data["tx"][0][None] - p[:, None]
        rx = data["rx"][None] - p[:, None]
        incoming = data["tmask"][0] & (np.einsum("pti,pi->pt", tx, n) > 0)
        outgoing = data["rmask"] & (np.einsum("pri,pi->pr", rx, n) > 0)
        delta = p[None, :] - p[:, None]
        links = data["edge"] & (
            np.linalg.norm(delta, axis=-1) > 4 * 299792458 / carrier
        )
        links &= (np.einsum("pqi,pi->pq", delta, n) > 0) & (
            np.einsum("pqi,qi->pq", -delta, n) > 0
        )
    ingress, egress = incoming.any(1), outgoing.any(1)
    direct = ingress & egress
    two = links & np.logical_and.outer(ingress, egress)
    return dict(
        active_static_patches=int((direct & ~actor).sum()),
        active_actor_patches=int((direct & actor).sum()),
        actor_TX_legs=int(incoming[actor].sum()),
        actor_RX_legs=int(outgoing[actor].sum()),
        directed_patch_edges=int(links.sum()),
        two_interaction_actor_edges=int(
            (two & np.logical_or.outer(actor, actor)).sum()
        ),
    )


def evaluate(geometry, fit, study, include_direct=False):
    manifest = read(geometry / "manifest.json")
    sources = {}
    noise = 7.319866453692637e-15  # maximum archived same-seed floor in the 63-case campaign
    rows = {}
    partial = {}
    bank = {}
    multi = {}
    visibility_coverage = {}
    scale = manifest["scale"]
    direct = (
        fixed_direct(study, manifest) if include_direct and scale == "full64" else None
    )
    if direct:
        physical, _ = read_groups(
            study.parent.parent, scale, "validation", with_channels=False
        )
    label_scope = study / "convergence-l40"
    for split in ("train", "validation"):
        rows[split] = {}
        for group in manifest["groups"][split]:
            tag = group["group"]
            path = fit / split / f"{tag}.npz"
            sources[f"{split}/{tag}"] = digest(path)
            with np.load(path, allow_pickle=False) as f:
                h = f["h"]
                forecasts = {m: f[m] for m in f.files if m != "h"}
            if direct and split == "validation":
                _, tags, states, _ = physical[tag]
                if tags != group["tags"]:
                    raise ValueError("Direct baseline action labels differ")
                forecasts.update(direct_predictions(states, h.shape, direct))
            if not all(np.isfinite(a).all() for a in forecasts.values()):
                raise ValueError("Nonfinite wave result")
            rows[split][tag] = score(group["tags"], h, forecasts, noise)
            visibility_coverage[f"{split}/{tag}"] = support_coverage(
                geometry / split / f"{tag}.npz", manifest["carrier"]
            )
            multi[tag] = dict(
                order2=energy_ratio(
                    forecasts["physical_2"] - forecasts["physical_1"], h
                ),
                order3=energy_ratio(
                    forecasts["physical_3"] - forecasts["physical_2"], h
                ),
                learned=energy_ratio(
                    forecasts["neural_3"] - forecasts["physical_3"], h
                ),
            )
            directory = label_scope / scale / split / tag / "seed42_500k"
            if directory.is_dir():
                selected = ["control", "positive", "combined"]
                index = [group["tags"].index(t) for t in selected]
                high = []
                for a in selected:
                    with np.load(
                        directory / a / "channel.npz", allow_pickle=False
                    ) as native:
                        high.append(native["H"][:, 0])
                comparison = {name: pred[index] for name, pred in forecasts.items()}
                comparison["original_100k"] = h[index]
                partial[f"{split}/{tag}"] = score(
                    selected, np.stack(high), comparison, noise
                )
    reference = read(study / f"bank-oracle-{scale}.json")
    bank["deterministic_bank_validation"] = reference["summary"]["validation"][
        "methods"
    ]["deterministic_8"]
    if scale == "full64":
        switch = read(study / "bank-switch-full64.json")["summary"]["validation"][
            "methods"
        ]
        for k in ("proposal_100k_8", "proposal_1m_8"):
            bank[k] = switch[k]
    return dict(
        scale=scale,
        fit=read(fit / "fit.json"),
        sources=sources,
        groups=rows,
        aggregate={fold: aggregate(group) for fold, group in rows.items()},
        highest_budget_provisional_pairs=partial,
        reference_baselines=bank,
        propagation_order_energy=multi,
        direct_checkpoint_sha256=direct[2] if direct else None,
        visibility_coverage=visibility_coverage,
        label_scope="100k frozen developmental protocol. 500k is a cross-budget diagnostic; no test access.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--include-direct",
        action="store_true",
        help="Evaluate original Full64 direct weights on validation",
    )
    p.add_argument("--study", type=Path, default=RUN_ROOT / "accelerated/physics-study")
    a = p.parse_args()
    if a.out.exists():
        p.error("Specify a new output")
    atomic_json(a.out, evaluate(a.geometry, a.fit, a.study, a.include_direct))


if __name__ == "__main__":
    main()
