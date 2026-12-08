"""Compare Full64 aperture/capacity pairs and execute the legal environment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json, digest
from nwt_native_results import load_json
from nwt_production import RUN_ROOT
from pnwo_aperture import anchor, decode
from pnwo_geometry import legal_context, read_groups
from pnwo_high_order import FirstHit, Mesh, prepare
from pnwo_identity_live import subset
from pnwo_local_modes import LocalModes
from pnwo_modal_numpy import context, network, synth
from pnwo_spatial_evaluate import measured, metrics
from pnwo_spatial_transport import exact, render, transport
import pnwo_v2_mechanics as control
from wiwo_ma.neural_sim.experiment import rates
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.storage import plain


def validate(pack, fits, archive):
    report = {}
    for n in (1, 2, 3, 4):
        (path,) = pack.glob(f"validation-*-p{n}.npz")
        with np.load(path, allow_pickle=False) as f:
            field = dict(f.items())
        high, low, tags = field["high"], field["low"], field["tags"].tolist()
        estimates = {
            "dense": high,
            "local_Jones": field["local"],
            "cross_panel_Jones": render(field),
            **{
                k: field[k]
                for k in ("spatial_interpolation", "modal_SVD", "modal_ridge")
            },
        }
        parity = {}
        for root in fits:
            model = load_json(root / "result.json")
            params = model["parameters"]
            with np.load(root / path.name, allow_pickle=False) as p:
                with np.load(root / "weights.npz", allow_pickle=False) as w:
                    weights = dict(w.items())
                for kind in ("data", "physical"):
                    value = synth(field, network(field, weights, kind), kind)
                    np.testing.assert_allclose(value, p[kind], atol=1e-10, rtol=1e-5)
                    label = f"{kind}_{params}"
                    parity[label] = float(np.max(np.abs(value - p[kind])))
                    estimates[label] = p[kind]
        all_field = {k: h + low for k, h in estimates.items()}
        # Raw-native absolute and decision metrics are distinct from the dense
        # finite reference used to train the spatial approximation.
        report[str(n)] = dict(
            high_order=metrics(tags, high, estimates),
            dense_teacher=metrics(tags, low + high, all_field),
            raw_native=metrics(tags, field["native"], all_field),
            torch_numpy_max_abs=parity,
        )
    return dict(
        apertures=report,
        archived_deterministic_raw=load_json(archive)["reference_baselines"][
            "deterministic_bank_validation"
        ],
        torch_timing_receipts={str(p): digest(p / "result.json") for p in fits},
    )


def branch(mesh, discovery, cfg, states, budget, aperture, weights, shared=False):
    events = {}

    def measure(key, fn):
        data, seconds = measured(fn)
        events[key] = seconds
        return data

    def prep(views, orders):
        return prepare(
            mesh,
            cfg,
            views,
            budget,
            5.0,
            actor_aims=192,
            orders=orders,
            discovery=discovery,
        )[0]

    panels, sample, svd = aperture
    started = perf_counter()
    if sample.shape[1] == 4:
        packet = measure("geometry", lambda: prep(states, (0, 1, 2, 3)))
        predicted = measure("dense_synthesis", lambda: exact(packet, (0, 1, 2, 3)))
        return {"dense": predicted}, dict(**events, total_s=perf_counter() - started)
    low = measure("geometry_full_low", lambda: prep(states, (0, 1)))
    high = measure("geometry_sparse_high", lambda: prep(subset(states, sample), (2, 3)))
    base = measure("full_low_synthesis", lambda: exact(low, (0, 1)))
    field = measure(
        "physical_modal_transport",
        lambda: transport(
            cfg,
            states,
            high,
            panels,
            sample,
            neighbors=1,
            mesh=mesh,
            share_operands=shared,
        ),
    )
    prepared = measure("coherent_context", lambda: context(field))
    x = measure(
        "network_forward", lambda: network(field, weights, "physical", prepared)
    )
    prediction = measure(
        "coherent_synthesis", lambda: synth(field, x, "physical") + base
    )
    end = perf_counter()
    deterministic, det_time = measured(lambda: render(field) + base)
    svd_field, svd_time = measured(
        lambda: (
            decode(
                exact(high, (2, 3)),
                anchor(states, high["carrier"], high["offsets"]),
                panels,
                sample,
                svd,
            )
            + base
        )
    )
    elapsed = end - started
    common = (
        events["geometry_full_low"]
        + events["geometry_sparse_high"]
        + events["full_low_synthesis"]
    )
    return {
        "neural": prediction,
        "deterministic_Jones": deterministic,
        "SVD": svd_field,
    }, dict(
        **events,
        total_s=elapsed,
        deterministic_Jones_s=common + events["physical_modal_transport"] + det_time,
        SVD_s=common + svd_time,
        borrowed=len(field["borrowed"][field["borrowed"]]),
        angular_evaluations=int(field["operand_evaluations"]),
        modal_rows=len(field["row"]),
    )


def action_bank(cfg, count):
    bs = cfg["base_stations"][0]
    out = []
    for i, first in enumerate(control.actions(cfg, count)):
        if i % 4 == 3:
            for j in (2, 3):
                fraction = (i + 1) / 129.0
                first.append(
                    constrained_target(
                        cfg,
                        bs["id"],
                        bs["panels"][j]["id"],
                        [0.0, (-1) ** j * 0.0005 * fraction, 0.0],
                        [0.0, 0.0, (-1) ** j * 0.0005 * fraction],
                    )
                )
        out.append(first)
    return out


def execute(args):
    apertures = {}
    for n in range(1, 5):
        with np.load(args.ports / f"ports-{n}.npz", allow_pickle=False) as f:
            apertures[n] = [f[k] for k in ("panels", "selected", "svd")]
    with np.load(args.weights, allow_pickle=False) as f:
        weights = dict(f.items())
    group, (cfg, _, states, _) = next(
        iter(
            read_groups(RUN_ROOT, "full64", "validation", with_channels=False)[
                0
            ].items()
        )
    )
    mesh, compile_time = measured(lambda: Mesh(cfg, FirstHit(args.first_hit), "full64"))
    locator = LocalModes(mesh)

    def warm(inputs):
        _, row = prepare(
            mesh,
            cfg,
            inputs[:1],
            args.rays,
            5.0,
            actor_aims=192,
            orders=(0,),
            discovery=locator,
        )
        return row["geometry_s"]

    cold = warm(states)
    sweep = {}
    shared = args.shared_operands
    parity = None
    for n in range(1, 5):
        y, t = branch(
            mesh, locator, cfg, states, args.rays, apertures[n], weights, shared
        )
        if shared and n == args.live_ports:
            original, old = branch(
                mesh, locator, cfg, states, args.rays, apertures[n], weights
            )
            np.testing.assert_allclose(
                y["neural"], original["neural"], atol=1e-12, rtol=1e-10
            )
            parity = dict(
                CSI_max_abs=float(abs(y["neural"] - original["neural"]).max()),
                shared_transport_s=t["physical_modal_transport"],
                uncached_transport_s=old["physical_modal_transport"],
                uncached_angular_evaluations=old["angular_evaluations"],
            )
        sweep[n] = t
        print("aperture", n, t, flush=True)
    world, tick = legal_context("full64", group, cfg)
    _, prefix = measured(lambda: world.advance_to(max(0.0, (tick - 40) // 10 / 10)))
    control._WORLD, control._STOP, control._SNAPSHOT = (
        world,
        tick / 100,
        world.snapshot(),
    )
    choices = action_bank(cfg, max(args.actions))
    expected = plain(control.execute(choices[0])[0])
    actions = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("fork")) as pool:
        for n in args.actions:
            moved, mechanics = measured(
                lambda: list(pool.map(control.execute, choices[:n], chunksize=1))
            )
            if plain(moved[0][0]) != expected:
                raise ValueError("Parallel mechanics returned a different pose")
            actual = [x[0] for x in moved]
            cache, prepare_s = measured(lambda: warm(actual))
            dense_t, neural_t, observed = [], [], []
            error, energy, delta_error, delta_energy = [], [], [], []
            phases, dense_rewards, neural_rewards = [], [], []
            control_h = control_y = None
            for i in range(0, n, 32):
                take = actual[i : i + 32]
                y, td = branch(
                    mesh, locator, cfg, take, args.rays, apertures[4], weights
                )
                q, tn = branch(
                    mesh,
                    locator,
                    cfg,
                    take,
                    args.rays,
                    apertures[args.live_ports],
                    weights,
                    shared,
                )
                hd, hn = y["dense"], q["neural"]
                dense_t.append(td)
                neural_t.append(tn)
                if control_h is None:
                    control_h, control_y = hd[0].copy(), hn[0].copy()

                def power(z):
                    return np.sum(abs(z) ** 2, axis=(1, 2, 3))

                error.extend(power(hn - hd))
                energy.extend(power(hd))
                delta_error.extend(power((hn - control_y) - (hd - control_h)))
                delta_energy.extend(power(hd - control_h))
                for d, pred in zip(hd, hn, strict=True):
                    keep = abs(d) > abs(d).max() * 1e-3
                    phases.append(
                        np.quantile(abs(np.angle(pred[keep] * d[keep].conj())), 0.95)
                    )
                    dense_rewards.append(rates(d[:, None])[0])
                    neural_rewards.append(rates(pred[:, None])[0])
                observed.append(len(take))
            overhead = prefix + mechanics + prepare_s
            has_delta = np.asarray(delta_energy)[1:] > 1e-30
            score = (
                np.array(delta_error)[1:][has_delta]
                / np.array(delta_energy)[1:][has_delta]
            )
            actions[n] = dict(
                mechanics_s=mechanics,
                prefix_s=prefix,
                discovery_and_first_LOS_s=cache,
                dense_s=overhead + sum(x["total_s"] for x in dense_t),
                neural_s=overhead + sum(x["total_s"] for x in neural_t),
                Jones_s=overhead + sum(x["deterministic_Jones_s"] for x in neural_t),
                dense_stages=dense_t,
                neural_stages=neural_t,
                dense_reference_CSI_NMSE=float(
                    np.median(np.array(error) / np.array(energy))
                ),
                dense_reference_delta_NMSE=float(np.median(score))
                if len(score)
                else None,
                confirmed_outputs=sum(observed),
                maximum_joint_commands=max(map(len, choices[:n])),
                dense_reference_phase_tail_rad=float(np.quantile(phases, 0.95)),
                dense_reference_MRT_regret_bits_per_s_Hz=float(
                    max(dense_rewards) - dense_rewards[np.argmax(neural_rewards)]
                ),
            )
            print("legal", n, actions[n]["dense_s"], actions[n]["neural_s"], flush=True)
    return dict(
        mesh_compile_s=compile_time,
        cold_discovery_and_first_LOS_s=cold,
        warm_aperture_sweep=sweep,
        live_ports=args.live_ports,
        shared_angular_operands=shared,
        shared_operand_parity=parity,
        actions=actions,
        scope="Same cached route discovery, sampled high-order finite solves, exact legal dynamics, full 64-port output",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    modes = p.add_subparsers(dest="mode", required=True)
    score = modes.add_parser("score")
    score.add_argument("--pack", type=Path, required=True)
    score.add_argument("--fits", type=Path, nargs="+", required=True)
    score.add_argument("--archived-eval", type=Path, required=True)
    live = modes.add_parser("live")
    live.add_argument("--weights", type=Path, required=True)
    live.add_argument("--ports", type=Path, required=True)
    live.add_argument("--first-hit", type=Path, required=True)
    live.add_argument("--rays", type=int, default=2048)
    live.add_argument("--live-ports", type=int, choices=(1, 2, 3), default=2)
    live.add_argument("--actions", type=int, nargs="+", default=[1, 8, 32, 128])
    live.add_argument("--shared-operands", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh output")
    result = (
        validate(a.pack, a.fits, a.archived_eval) if a.mode == "score" else execute(a)
    )
    atomic_json(a.out, result)


if __name__ == "__main__":
    main()
