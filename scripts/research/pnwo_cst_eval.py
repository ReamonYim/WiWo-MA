"""Independent native evaluation, fixed-geometry resolution tests and EDoF audit."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pnwo_cst_fit import (
    digest,
    indices,
    load_model,
    open_fold,
    operator_inputs,
    read,
    save,
)
from pnwo_cst_model import direct_channel
from pnwo_dynamic_train import classify_events, describe, measures, ratio

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEGACY = (
    ROOT / "artifacts/neural_sim_v3/production-01/dynamic-144/results/cpu-v1/test.json"
)


def amplitude(x, y):
    return ratio(abs(x), abs(y))


def beam_gain(p, y):
    battery = p.conj() / np.linalg.norm(p, axis=1, keepdims=True).clip(1e-15)
    return float(np.mean(abs(np.sum(y * battery, axis=1)) ** 2) / y.shape[0])


def metrics(h, y):
    info = measures(y, h)
    info["amplitude_nmse"] = [amplitude(p, t) for p, t in zip(h, y, strict=True)]
    info["deployed_beam_gain"] = [beam_gain(p, t) for p, t in zip(h, y, strict=True)]
    return info


def resolution(model, frames, bins, ports):
    # Model weights and the scene/environment view are identical for all queries.
    answers = defaultdict(list)
    complement = [i for i in range(64) if i not in ports.tolist()]
    overlap = []
    edge = []
    for d in frames:
        data = operator_inputs(d, model.spec)
        native, _ = model(data, d["offsets"])
        y = d["H"]
        for key, pred, target in (
            (
                "seen_32ports_16tones",
                native[:, :, ports][..., bins],
                y[:, :, ports][..., bins],
            ),
            ("seen_32ports_64tones", native[:, :, ports], y[:, :, ports]),
            ("fine_64ports_64tones", native, y),
            (
                "novel_32port_indices_64tones",
                native[:, :, complement],
                y[:, :, complement],
            ),
        ):
            answers[key].append(metrics(pred.cpu().numpy(), target.cpu().numpy()))
        small, _ = model(operator_inputs(d, model.spec, tx=ports), d["offsets"][bins])
        overlap.append(float((small - native[:, :, ports][..., bins]).abs().max()))
        refined, _ = model(data, d["offsets95"])
        torch.testing.assert_close(
            d["H95"][..., [0, -1]], y[..., [0, -1]], atol=2e-10, rtol=3e-5
        )
        edge.append(float((refined[..., [0, -1]] - native[..., [0, -1]]).abs().max()))
        answers["fine_64ports_95tones_same_span"].append(
            metrics(refined.cpu().numpy(), d["H95"].cpu().numpy())
        )
    return dict(
        queries={
            k: {
                x: describe([v for row in values for v in row[x]])
                for x in ("CSI", "Delta_H", "phase", "amplitude_nmse")
            }
            for k, values in answers.items()
        },
        shared_native_grid_max_abs=max(overlap),
        same_band_edge_max_abs=max(edge),
    )


def dof(pack, lock, cfg, device):
    base = pack / "train"
    manifest = read(base / "manifest.json")
    if digest(base / "manifest.json") != lock["development_sha256"]["train"]:
        raise ValueError("Changed training covariance reference")
    tones, ports = indices(cfg, device)
    tonos, antennas = tones.cpu().numpy(), ports.cpu().numpy()
    cov = np.zeros((len(antennas), len(antennas)), complex)
    widths = []
    speed = []
    for name, hash_value in manifest["paths"].items():
        path = base / f"{name}.npz"
        if digest(path) != hash_value:
            raise ValueError("Changed training-only input")
        with np.load(path, allow_pickle=False) as x:
            H = x["H"][:, :, antennas][..., tonos]
            samples = (
                np.moveaxis(H, 2, -1).reshape(-1, len(antennas)).astype(np.complex128)
            )
            # One snapshot contributes a positive-semidefinite port second moment.
            cov += samples.conj().T @ samples
            xyz = x["tx"].reshape(3, 16, 4, 3)
            widths.extend(np.linalg.norm(xyz[:, :, 3] - xyz[:, :, 0], axis=-1).ravel())
            speed.append(float(x["actor_speed"]))
    lam = 299792458 / 2.8e9

    def spectrum(mat):
        s = np.linalg.eigvalsh(mat)[::-1].clip(0)
        p = s / s.sum()
        return dict(
            rank95=int(np.searchsorted(p.cumsum(), 0.95) + 1),
            effective_rank=float(1 / (p @ p)),
            normalized_covariance_eigenvalues=p.tolist(),
            normalized_singular_values=np.sqrt(p).tolist(),
        )

    return dict(
        wavelength_m=lam,
        panel_diagonal_m=[min(widths), max(widths)],
        ideal_1d_diagonal_reference_dof=int(np.ceil(2 * np.median(widths) / lam) + 1),
        analysis="Training diagonal ports only. Spectrum is a sampled second moment, not a whole-aperture Landau–Pollak bound.",
        joint_port_count=len(antennas),
        joint=spectrum(cov),
        individual_panels=[
            spectrum(cov[i : i + 2, i : i + 2]) for i in range(0, len(cov), 2)
        ],
        train_actor_speed_range_m_s=[min(speed), max(speed)],
    )


def test(a, device):
    path = a.fit / "frozen.json"
    lock = read(path)
    if (
        lock["selection_folds"] != ["train", "validation"]
        or lock["status"] != "frozen"
        or not (a.fit / "validation.json").is_file()
        or read(a.fit / "validation.json")["freeze_sha256"] != digest(path)
    ):
        raise ValueError("Run and lock validation before using the test fold")
    models = {name: load_model(a.fit, lock, name, device) for name in lock["models"]}
    test_rows, manifest = open_fold(a.pack, "test", device, path)
    if manifest["plan_sha256"] != lock["data_plan_sha256"]:
        raise ValueError("Native fold is not bound to the model freeze")
    audit = read(a.audit)
    if digest(a.legacy) != audit["source_files"]["test.json"]:
        raise ValueError("Changed historical baseline results")
    history = read(a.legacy)
    if history["test_tracks"] != sorted({d["route"] for d in test_rows}):
        raise ValueError("Baseline was evaluated on other routes")
    summary, timed_rows, indicators = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    temporal = defaultdict(list)
    previous = {}
    for d in test_rows:
        meta = dict(id=d["id"], route=d["route"], event=d["event"], step=int(d["step"]))
        y = d["H"].cpu().numpy()
        los = d["los_target"].cpu().numpy()
        support = d["actor_target"].cpu().numpy()
        known = d["actor_known"].cpu().numpy()
        pred = {
            name: model(operator_inputs(d, model.spec), d["offsets"])
            for name, model in models.items()
        }
        pred["single_direct_physics"] = (direct_channel(d, d["offsets"]), None)
        pred["Full_RT_oracle"] = (d["H"], None)
        for name, (h, z) in pred.items():
            h = h.cpu().numpy()
            summary[name].append(dict(**meta, **metrics(h, y)))
            if z is not None or name == "Full_RT_oracle":
                support_pred = support if z is None else z.cpu().numpy() >= 0
                indicators[name].append((meta, support, support_pred, known))
            pt = previous.get((name, d["route"]))
            if pt is not None:
                h0, y0, los0, actor0 = pt
                mask = (los == los0) & (support == actor0)
                temporal[name].append(ratio((h - h0)[mask], (y - y0)[mask]))
            previous[name, d["route"]] = h, y, los, support
        timed_rows[d["route"]].append(float(d["timestamp"]))
        print("evaluated", d["id"], flush=True)
    bins, ports = indices(lock["config"], device)
    modes = dof(a.pack, lock, lock["config"], device)
    speed_low, speed_high = modes["train_actor_speed_range_m_s"]
    conditions = {
        d["id"]: dict(
            speed_outside_train=not (speed_low <= float(d["actor_speed"]) <= speed_high)
        )
        for d in test_rows
    }
    aggregate = {}
    for name, rows in summary.items():
        aggregate[name] = {
            k: describe([v for row in rows for v in row[k]])
            for k in (
                "CSI",
                "Delta_H",
                "phase",
                "delta_phase",
                "amplitude_nmse",
                "deployed_beam_gain",
            )
        }
        for k in ("native_sum_rate", "native_mrt_regret", "deployed_mrt_rate"):
            aggregate[name][k] = describe([row[k] for row in rows])
        aggregate[name]["temporal_field_delta_stable_link_nmse"] = describe(
            temporal[name]
        )
        if indicators[name]:
            aggregate[name]["actor_link_events"] = classify_events(indicators[name])
        aggregate[name]["raw"] = rows
    baselines = {
        name: {
            k: v.get(k)
            for k in (
                "CSI",
                "Delta_H",
                "phase",
                "native_sum_rate",
                "native_mrt_regret",
                "deployed_mrt_rate",
                "support",
            )
        }
        for name, v in history["models"].items()
        if name
        in (
            "static_PNWO",
            "pure_physical_dynamic_visibility_only",
            "dynamic_Jones_no_learning",
            "proposed",
            "direct_matched",
        )
    }
    baselines["dynamic_neural_Jones"] = baselines.pop("proposed")
    answers = {
        name: resolution(models[name], test_rows, bins, ports)
        for name in ("coordinate", "ufno", lock["primary"])
    }
    out = a.fit / "test.json"
    if out.exists():
        raise FileExistsError(out)
    save(
        out,
        dict(
            frozen_sha256=digest(path),
            algorithm_sha256=digest(Path(__file__)),
            test_h5_sha256=manifest["native_sha256"],
            device=str(device),
            groups=len(test_rows),
            states=3 * len(test_rows),
            test_tracks=sorted(timed_rows),
            models=aggregate,
            historical_baselines=baselines,
            resolution=answers,
            EDoF=modes,
            ood=dict(
                held_out_routes=sorted(timed_rows),
                condition_by_group=conditions,
                additional_carrier_or_bandwidth="unmeasured",
                free_space_new_3D_positions="no native labels",
                rollout="current actor + strictly earlier state; no future-label use or unknown-actor forecast",
            ),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--legacy", type=Path, default=DEFAULT_LEGACY)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("Require a visible CUDA device")
    with torch.inference_mode():
        test(a, device)


if __name__ == "__main__":
    main()
