"""Frozen-fold Town02 study for the newly reconstructed finite modes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import resource
from time import perf_counter

import h5py
import numpy as np

from nwt_accel_pipeline import atomic_json, event
from nwt_accel_physics import aggregate as accumulate
from nwt_group_store import table_dict
from nwt_native_support import ACTOR_PREFIX, file_tables
from nwt_production import BASE, RUN_ROOT
from pnwo_evaluate import aggregate, energy_ratio, score
from pnwo_geometry import read_groups
from pnwo_high_order import FirstHit, Mesh, compile_first_hit, prepare
from pnwo_v2_geometry import physical
from wiwo_ma.platform.config import frequency_offsets


def check_support(packet, model, tables, native, direct, tolerance=0.002):
    """Same physical link, order, actor subsequence and all vertices within tolerance."""
    n_tx = native.shape[2]
    inverse = packet["inverse"][0]
    estimated = {}
    for order in (1, 2, 3):
        p = f"o{order}_"
        by_link = defaultdict(list)
        if p + "link" in packet:
            arr = packet[p + "link"]
            for i, link in enumerate(arr):
                by_link[int(link)].append(i)
        estimated[order] = (by_link, set())
    ref = {}
    for name in (
        "los",
        "static_1",
        "static_2",
        "static_3",
        "actor_only",
        "actor_static",
    ):
        ref[name] = dict(
            available=0,
            matched=0,
            field=np.zeros_like(native, dtype=complex),
            missed=np.zeros_like(native, dtype=complex),
        )
    for tab in tables:
        depth = np.count_nonzero(tab["interaction_types"], axis=1)
        maps = json.loads(str(tab["object_map_json"]))
        dynamic = np.isin(
            tab["object_ids"],
            [int(k) for k, v in maps.items() if v.startswith(ACTOR_PREFIX)],
        )
        categories = np.array(
            [f"static_{d}" if d else "los" for d in depth], dtype="U15"
        )
        categories[dynamic.any(1)] = "actor_static"
        categories[dynamic.any(1) & (dynamic.sum(1) == depth)] = "actor_only"
        found = np.zeros(len(depth), bool)
        for i, (u, t, order) in enumerate(
            zip(tab["user"], tab["tx_port"], depth, strict=True)
        ):
            if order == 0:
                found[i] = int(u * packet["dims"][1] + inverse[t]) in direct
                continue
            p = f"o{order}_"
            matches, already = estimated[order]
            rows = matches.get(u * packet["dims"][1] + inverse[t])
            if not rows:
                continue
            r = np.asarray(rows)
            same_actor = (packet[p + "actor_bounces"][r] == dynamic[i, :order]).all(
                axis=1
            )
            distance = np.linalg.norm(
                packet[p + "vertices"][r] - tab["vertices"][i, :order], axis=-1
            )
            suitable = same_actor & (distance.max(1) < tolerance)
            if suitable.any():
                found[i] = True
                already.update(r[suitable].tolist())
        vals = tab["coefficient"].astype(complex)[:, None] * np.exp(
            -2j * np.pi * tab["delay_s"][:, None] * packet["offsets"]
        )
        links = tab["user"] * n_tx + tab["tx_port"]
        for kind, row in ref.items():
            selected = categories == kind
            dropped = selected & ~found
            row["available"] += int(selected.sum())
            row["matched"] += int((selected & found).sum())
            row["field"] += accumulate(vals[selected], links[selected], native.shape)
            row["missed"] += accumulate(vals[dropped], links[dropped], native.shape)
    np.testing.assert_allclose(
        sum(x["field"] for x in ref.values()), native, atol=2e-10, rtol=3e-5
    )
    pred = {"los": model["o0"]}
    for order in (1, 2, 3):
        pred[f"static_{order}"] = model[f"o{order}"] - model[f"vehicle_{order}"]
    pred["actor_only"] = sum(model[f"vehicle_only_{j}"] for j in (1, 2, 3))
    pred["actor_static"] = sum(
        model[f"vehicle_{j}"] - model[f"vehicle_only_{j}"] for j in (1, 2, 3)
    )
    values = {}
    for kind, row in ref.items():
        a = row["available"]
        norm = energy_ratio(row["field"], native)
        values[kind] = dict(
            native_raw_records=a,
            matched_raw_records=row["matched"],
            matched_fraction=row["matched"] / a if a else None,
            native_coherent_energy=norm,
            omitted_native_coherent_energy=energy_ratio(row["missed"], native),
            synthesized_class_relative_nmse=energy_ratio(
                pred[kind][0, :, None] - row["field"], row["field"]
            )
            if norm
            else None,
        )
    values["all_orders_omitted_energy"] = energy_ratio(
        sum(row["missed"] for row in ref.values()), native
    )
    values["distinct_matched_model_modes_by_order"] = {
        str(k): len(v[1]) for k, v in estimated.items()
    }
    return values


def audit(packet, model, tables, native):
    return check_support(packet, model, tables, native, set(packet["o0_link"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--root", type=Path, default=RUN_ROOT)
    cli.add_argument("--rays", nargs="+", type=int, default=[512, 2048])
    cli.add_argument("--train-groups", type=int, default=4)
    cli.add_argument("--radius", type=float, default=5.0)
    cli.add_argument("--actor-aims", type=int, default=0)
    cli.add_argument("--nested", action="store_true")
    cli.add_argument("--warm-check", action="store_true")
    cli.add_argument("--skip-cost-poses", action="store_true")
    args = cli.parse_args()
    if (
        args.train_groups < 0
        or min(args.rays) < 16
        or args.radius <= 0
        or args.actor_aims < 0
    ):
        cli.error("Use positive numerical budgets")
    args.out.mkdir(parents=True, exist_ok=False)
    shared = args.out / "first-hit.so"
    compile_first_hit(shared)
    train, tra_sha = read_groups(args.root, "full64", "train")
    val, val_sha = read_groups(args.root, "full64", "validation")
    cfg = next(iter(train.values()))[0]
    start = perf_counter()
    scene = Mesh(cfg, FirstHit(shared), "full64")
    report = dict(
        mesh_triangles=scene.static_count,
        actor_triangles=len(scene.actor_tri),
        setup_s=perf_counter() - start,
        train_sha256=tra_sha,
        validation_sha256=val_sha,
        development={},
        scope="Geometry-only discovery and path synthesis, frozen development folds only",
    )
    atomic_json(args.out / "progress.json", report)
    for fold, groups in [
        ("validation", val),
        ("train", dict(list(train.items())[: args.train_groups])),
    ]:
        report["development"][fold] = {}
        (args.out / fold).mkdir()
        file = args.root / "merged" / "full64" / fold / "native.h5"
        with h5py.File(file) as db:
            for key, (cfg, tags, states, target) in groups.items():
                case = {}
                report["development"][fold][key] = case
                options = args.rays if fold == "validation" else [max(args.rays)]
                for rays in sorted(options):
                    packet, receipt = prepare(
                        scene,
                        cfg,
                        states,
                        rays,
                        args.radius,
                        actor_aims=args.actor_aims,
                        nested=args.nested,
                    )
                    begin = perf_counter()
                    mode = physical(packet, classes=True)
                    coherent = sum(mode[f"o{order}"] for order in range(4))
                    receipt.update(
                        synthesis_s=perf_counter() - begin,
                        high_orders_energy=energy_ratio(
                            mode["o2"] + mode["o3"], target
                        ),
                        orders_energy={
                            str(k): energy_ratio(mode[f"o{k}"], target)
                            for k in range(4)
                        },
                        actor_energy=energy_ratio(
                            sum(mode[f"vehicle_{j}"] for j in (1, 2, 3)), target
                        ),
                        rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        / 1024.0,
                    )
                    if (
                        args.warm_check
                        and fold == "validation"
                        and rays == max(args.rays)
                    ):

                        def warm(selected):
                            return prepare(
                                scene,
                                cfg,
                                selected,
                                rays,
                                args.radius,
                                actor_aims=args.actor_aims,
                                nested=args.nested,
                            )

                        one, one_cost = warm(states[-1:])
                        joint, joint_cost = warm(states)
                        if not (
                            one_cost["shared_discovery_reused"]
                            and joint_cost["shared_discovery_reused"]
                        ):
                            raise AssertionError(
                                "Unchanged environment did not reuse the finite-route discovery"
                            )
                        single = sum(physical(one).values())[0]
                        batch = sum(physical(joint).values())
                        np.testing.assert_allclose(
                            single, coherent[-1], rtol=1e-10, atol=1e-13
                        )
                        np.testing.assert_allclose(
                            batch, coherent, rtol=1e-10, atol=1e-13
                        )
                        receipt["warm_reuse"] = dict(
                            single_geometry_s=one_cost["geometry_s"],
                            grouped_geometry_s=joint_cost["geometry_s"],
                            single_vs_group_max_abs=float(
                                abs(single - coherent[-1]).max()
                            ),
                            cold_vs_warm_max_abs=float(abs(batch - coherent).max()),
                        )
                    metrics = score(
                        tags,
                        target,
                        {
                            "all": coherent,
                            "without_order_3": coherent - mode["o3"],
                            "without_high_orders": mode["o0"] + mode["o1"],
                        },
                        7.32e-15,
                    )
                    g = db[key]["control"]
                    covered = (
                        audit(
                            packet,
                            mode,
                            (table_dict(x) for x in g["path_tables"].values()),
                            g["H"][:],
                        )
                        if "path_tables" in g
                        else None
                    )
                    case[str(rays)] = dict(
                        cost=receipt, scores=aggregate({key: metrics}), coverage=covered
                    )
                    event(
                        "high_order_group",
                        fold=fold,
                        group=key,
                        ray_budget=rays,
                        **receipt,
                    )
                    if rays == max(args.rays):
                        np.savez(
                            args.out / fold / f"{key}.npz",
                            native=target,
                            tags=tags,
                            **packet,
                        )
                    atomic_json(args.out / "progress.json", report)
    report["cost_poses"] = {}
    for name in () if args.skip_cost_poses else ("moving", "moving_with_joint_action"):
        root = BASE / "production-01/cost-gpu-0/full64" / name
        cfg = json.loads((root / "complete_paths/native-config.json").read_text())
        state = json.loads((root / "physical-state.json").read_text())
        packet, stats = prepare(
            scene,
            cfg,
            [state],
            max(args.rays),
            args.radius,
            actor_aims=args.actor_aims,
            nested=args.nested,
        )
        mode = physical(packet, classes=True)
        with np.load(root / "complete_paths/channel.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(packet["offsets"], frequency_offsets(cfg))
            coverage = audit(packet, mode, file_tables(root / "complete_paths"), f["H"])
        report["cost_poses"][name] = dict(cost=stats, coverage=coverage)
    atomic_json(args.out / "result.json", report)


if __name__ == "__main__":
    main()
