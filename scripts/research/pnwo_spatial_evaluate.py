"""Evaluate spatial neural transport against dense, sparse and native Full64 fields."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json, digest
from nwt_native_results import load_json
from nwt_production import BASE, RUN_ROOT
import nwt_reference_convergence as native
from pnwo_aperture import anchor, decode
from pnwo_evaluate import aggregate, score
from pnwo_geometry import legal_context, read_groups
from pnwo_high_order import FirstHit, Mesh, prepare
from pnwo_identity_live import subset
from pnwo_spatial_transport import exact, render, transport
import pnwo_v2_mechanics as control
from wiwo_ma.platform.storage import plain


def infer(field, weights, kind):
    def w(name):
        return weights[kind + "_" + name]

    x = ((field["features"] - w("center")) / w("spread")).astype(np.float32)
    h = np.tanh(x @ w("W0").T + w("b0")) @ w("W1").T + w("b1")
    gain = 2 / (1 + np.exp(-h[:, 0].astype(float)))
    angle = np.tanh(h[:, 1].astype(float))
    if kind == "data":
        return render(field, gain * np.exp(0.5j * np.pi * angle), raw=True)
    return render(field, gain, angle * (299792458.0 / (4 * field["carrier"])))


def measured(fn):
    t = perf_counter()
    value = fn()
    return value, perf_counter() - t


def metrics(tags, target, estimates):
    return aggregate({"development": score(tags, target, estimates, 7.32e-15)})


def evaluate(pack_path, replay, weights, extension):
    out = {}
    for path in sorted(pack_path.glob("validation-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            pack = dict(data.items())
        tags = pack["tags"].tolist()
        with np.load(replay / path.name, allow_pickle=False) as f:
            predictions = {k: f[k] for k in ("data", "physical")}
        parity = {}
        for k, values in predictions.items():
            q, _ = measured(lambda: infer(pack, weights, k))
            np.testing.assert_allclose(values, q, atol=1e-10, rtol=1e-5)
            parity[k] = float(np.max(np.abs(values - q)))
        high = {
            "neural_data": predictions["data"],
            "neural_polarimetric": predictions["physical"],
            "deterministic_polarimetric": render(pack),
            **{
                k: pack[k]
                for k in ("spatial_interpolation", "modal_SVD", "modal_ridge")
            },
            "dense_geometry": pack["high"],
        }
        all_field = {k: v + pack["low"] for k, v in high.items()}
        result = dict(
            high_geometry=metrics(tags, pack["high"], high),
            full_geometry=metrics(tags, pack["low"] + pack["high"], all_field),
            frozen_native_100k=metrics(tags, pack["native"], all_field),
            numpy_torch_max_abs=parity,
        )
        run = load_json(extension / "run.json")
        for n in (1_000_000, 2_000_000):
            subset_tags = list(native.TAGS)
            label = f"native_{n}"
            h = []
            for tag in subset_tags:
                key = (
                    Path("full64/validation")
                    / path.stem.removeprefix("validation-")
                    / f"seed42_{n}rays"
                    / tag
                )
                h.append(
                    native.load_solve(extension / key, run["solves"][key.as_posix()])[
                        1
                    ][:, 0]
                )
            i = [tags.index(t) for t in subset_tags]
            result[label] = metrics(
                subset_tags, np.stack(h), {k: v[i] for k, v in all_field.items()}
            )
        out[path.name] = result
    return out


def compare_time(mesh, cfg, states, panels, ports, svd, weights, rays):
    def prep(views, orders):
        return prepare(mesh, cfg, views, rays, 5.0, actor_aims=192, orders=orders)

    # Warm the same fixed discovery key for both paths. The cost is recorded once.
    (_, cold), setup_s = measured(lambda: prep(states[:1], (0,)))
    (dense, db), dense_geom = measured(lambda: prep(states, (0, 1, 2, 3)))
    direct, dense_readout = measured(lambda: exact(dense, (0, 1, 2, 3)))
    (low_p, low_b), low_s = measured(lambda: prep(states, (0, 1)))
    (sparse, sparse_b), high_s = measured(lambda: prep(subset(states, ports), (2, 3)))
    low, synth_low = measured(lambda: exact(low_p, (0, 1)))
    sampled, synth_sampled = measured(lambda: exact(sparse, (2, 3)))
    np.testing.assert_allclose(
        sampled,
        exact(dense, (2, 3))[:, :, ports.ravel()],
        atol=2e-13,
        rtol=1e-9,
    )
    field, build = measured(lambda: transport(cfg, states, sparse, panels, ports))
    q, tensor = measured(lambda: infer(field, weights, "physical"))
    det, raw_s = measured(lambda: render(field))
    lowrank, svd_s = measured(
        lambda: decode(
            sampled,
            anchor(states, dense["carrier"], dense["offsets"]),
            panels,
            ports,
            svd,
        )
    )
    predictions = {
        "neural": q + low,
        "deterministic_polarimetric": det + low,
        "modal_SVD": lowrank + low,
    }
    # The field transport includes its own exact sampling readout.
    base = low_s + high_s + synth_low
    return (
        predictions,
        direct,
        dict(
            discovery_and_first_los_s=setup_s,
            discovery_cache_initially_hit=cold["shared_discovery_reused"],
            measured_ports_match_dense=True,
            sparse_geometry_s=low_s + high_s,
            dense_geometry_s=dense_geom,
            dense_readout_s=dense_readout,
            dense_total_from_frozen_pose_s=dense_geom + dense_readout,
            sparse_transport_s=build,
            neural_scatter_s=tensor,
            neural_total_from_frozen_pose_s=base + build + tensor,
            transport_physics_total_from_frozen_pose_s=base + build + raw_s,
            SVD_total_from_frozen_pose_s=base + synth_sampled + svd_s,
            dense_modes={n: v["visible"] for n, v in db["orders"].items()},
            sampled_modes={n: v["visible"] for n, v in sparse_b["orders"].items()},
            transported_rows=len(field["row"]),
            actor_rows_in_sparse_seeds=sum(
                v["actor"] for v in sparse_b["orders"].values()
            ),
        ),
    )


def live(args, weights):
    group, (cfg, tags, states, _) = next(
        iter(
            read_groups(RUN_ROOT, "full64", "validation", with_channels=False)[
                0
            ].items()
        )
    )
    with np.load(args.ports, allow_pickle=False) as f:
        panels, ports, svd = (f[k] for k in ("panels", "selected", "svd"))
    mesh, build_s = measured(lambda: Mesh(cfg, FirstHit(args.first_hit), "full64"))
    _, _, frozen_timing = compare_time(
        mesh, cfg, states, panels, ports, svd, weights, args.rays
    )
    result = dict(
        offline_mesh_s=build_s,
        frozen_validation=frozen_timing,
        new_legal={},
        dynamic_actor={},
    )
    world, tick = legal_context("full64", group, cfg)
    _, prefix_s = measured(lambda: world.advance_to(max(0.0, (tick - 40) // 10 / 10)))
    control._WORLD, control._STOP, control._SNAPSHOT = (
        world,
        tick / 100,
        world.snapshot(),
    )
    actions = control.actions(cfg, max(args.actions))
    sanity = plain(control.execute(actions[0])[0])
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("fork")) as pool:
        for n in args.actions:
            moved, mech = measured(
                lambda: list(pool.map(control.execute, actions[:n], chunksize=1))
            )
            if plain(moved[0][0]) != sanity:
                raise RuntimeError("Parallel mechanics changed a pose")
            q, full, timings = compare_time(
                mesh, cfg, [s for s, _ in moved], panels, ports, svd, weights, args.rays
            )
            end_to_end = {
                k: prefix_s
                + mech
                + timings["discovery_and_first_los_s"]
                + timings[k + "_total_from_frozen_pose_s"]
                for k in ("dense", "neural", "transport_physics", "SVD")
            }
            result["new_legal"][str(n)] = dict(
                **timings,
                mechanics_s=mech,
                shared_history_s=prefix_s,
                from_common_start_wall_s=end_to_end,
                precision=metrics(
                    ["control", *(f"action-{i}" for i in range(1, n))], full, q
                )
                if n > 1
                else {
                    m: float(np.sum(abs(y - full) ** 2) / np.sum(abs(full) ** 2))
                    for m, y in q.items()
                },
            )
            print("legal", n, end_to_end, flush=True)
    cost = BASE / "production-01/cost-gpu-0/full64"
    for tag in ("moving", "moving_with_joint_action"):
        state = load_json(cost / tag / "physical-state.json")
        local_cfg = load_json(cost / tag / "complete_paths/native-config.json")
        q, _, timing = compare_time(
            mesh, local_cfg, [state], panels, ports, svd, weights, args.rays
        )
        with np.load(
            cost / tag / "complete_paths/channel.npz", allow_pickle=False
        ) as npz:
            h = npz["H"][:, 0]
        result["dynamic_actor"][tag] = dict(
            timestamp=state["timestamp"],
            **timing,
            vs_native_CSI_NMSE={
                m: float(np.sum(abs(y[0] - h) ** 2) / np.sum(abs(h) ** 2))
                for m, y in q.items()
            },
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--extension", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--actions", type=int, nargs="+")
    p.add_argument("--ports", type=Path)
    p.add_argument("--first-hit", type=Path)
    p.add_argument("--rays", type=int, default=2048)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh evaluation receipt")
    with np.load(a.weights, allow_pickle=False) as z:
        weights = dict(z.items())
    rows = evaluate(a.pack, a.replay, weights, a.extension)
    report = dict(validation=rows, model_sha256=digest(a.weights))
    if a.actions:
        report["live"] = live(a, weights)
    atomic_json(a.out, report)


if __name__ == "__main__":
    main()
