"""Prepare and evaluate adaptive finite-surface PNWO on the frozen development folds."""

import argparse
from pathlib import Path
from time import perf_counter
import resource

import numpy as np

from nwt_accel_pipeline import atomic_json, event
from nwt_accel_physics import wave_cpu
from nwt_production import RUN_ROOT
from pnwo_evaluate import aggregate, energy_ratio, score
from pnwo_geometry import read_groups
from pnwo_v2_geometry import (
    Atlas,
    angular_operands,
    pack_group,
    physical,
    stationary,
    unit,
)


def calibration():
    tx, rx = np.array([[1.0, 2.0, 3.0]]), np.array([[3.5, 3.0, 2.0]])
    radio = dict(
        carrier_hz=2.8e9,
        tx_pattern="iso",
        rx_pattern="iso",
        tx_polarization="V",
        rx_polarization="V",
    )
    offsets = np.array([-100e3, 0, 100e3])
    config = {"radio": radio}
    planes = np.array(
        [
            [[0, -5, -5], [0, 30, -5], [0, -5, 30]],
            [[-5, 0, -5], [30, 0, -5], [-5, 0, 30]],
            [[-5, -5, 0], [30, -5, 0], [-5, 30, 0]],
        ],
        dtype=float,
    )
    rotations = np.eye(3)[None]
    incident = {}
    for order in range(1, 4):
        # Flip exactly the visited coordinates, an independent closed-form
        # unfolding for mutually perpendicular planes.
        mirror = tx.copy()
        mirror[:, :order] *= -1
        expected = np.linalg.norm(mirror - rx, axis=1)
        n = np.eye(3)[None, :order]
        points, valid = stationary(tx, rx, planes[None, :order], n)
        if not valid.all():
            raise AssertionError("Calibration path misses its finite aperture")
        legs = np.diff(points, axis=1)
        lengths = np.linalg.norm(legs, axis=-1).sum(1)
        np.testing.assert_allclose(lengths, expected, rtol=1e-14)
        directions = unit(legs)
        expected_out = (
            directions[:, :-1]
            - 2 * np.sum(directions[:, :-1] * n, axis=-1)[..., None] * n
        )
        np.testing.assert_allclose(directions[:, 1:], expected_out, atol=2e-14)
        laws = np.broadcast_to([5.24, 0.04, 0.21, 0.0], (1, order, 4)).copy()
        values = angular_operands(points, n, laws, rotations, rotations, config)
        p = dict(
            inverse=np.array([[0]]),
            dims=np.array([1, 1]),
            offsets=offsets,
            carrier=np.array(radio["carrier_hz"]),
        )
        p.update({f"o{order}_{k}": v for k, v in values.items()})
        p[f"o{order}_link"] = np.array([0])
        predicted = physical(p)[f"o{order}"].ravel()
        expected = wave_cpu(
            radio,
            dict(
                legs=legs,
                normals=n,
                materials=laws,
                tx=rotations,
                rx=rotations,
                carrier=p["carrier"],
                offsets=offsets,
            ),
        ).ravel()
        np.testing.assert_allclose(predicted, expected, rtol=2e-14, atol=1e-17)
        moved = tx + [0.0, 0.0005, 0.0]
        moved_path, ok = stationary(moved, rx, planes[None, :order], n)
        if not ok.all() or np.array_equal(moved_path[:, 1:-1], points[:, 1:-1]):
            raise AssertionError("Continuous reflection did not move")
        unhittable = planes[None, :order] + [0.0, 100.0, 0.0]
        if stationary(tx, rx, unhittable, n)[1].any():
            raise AssertionError("Finite extent rejects an infinite-plane hit")
        incident[str(order)] = dict(
            length_m=float(lengths[0]),
            polarization_max_abs_error=float(abs(predicted - expected).max()),
            half_mm_max_hit_change=float(
                np.linalg.norm(moved_path[:, 1:-1] - points[:, 1:-1], axis=-1).max()
            ),
        )
    return incident


def rendering(packet, repeat):
    observations = []
    for _ in range(repeat):
        begin = perf_counter()
        physical(packet)
        observations.append(perf_counter() - begin)
    return dict(median=float(np.median(observations)), trials=observations)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=RUN_ROOT)
    p.add_argument("--scale", choices=("full64", "reduced"), default="full64")
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 64, 256])
    p.add_argument("--train-groups", type=int, default=8)
    p.add_argument("--val-groups", type=int, default=0)
    p.add_argument("--resolution-baselines", action="store_true")
    p.add_argument(
        "--local",
        action="store_true",
        help="Activate finite supports from RX geometry and a fixed BS envelope",
    )
    p.add_argument("--calibrate-only", action="store_true")
    a = p.parse_args()
    validated = calibration()
    a.out.mkdir(parents=True, exist_ok=False)
    atomic_json(a.out / "calibration.json", validated)
    if a.calibrate_only:
        return
    if min(a.sizes) < 8:
        p.error("Use at least eight finite surface leaves")
    before = perf_counter()
    train, train_sha = read_groups(a.root, a.scale, "train")
    val, val_sha = read_groups(a.root, a.scale, "validation")
    cfg = next(iter(train.values()))[0]
    atlas = Atlas(cfg, [r[2][0] for r in train.values()], max(a.sizes), a.scale)
    base = dict(
        scale=a.scale,
        physical_operators_source="mesh only; no native paths read",
        train_fold_sha256=train_sha,
        validation_fold_sha256=val_sha,
        build_s=atlas.build_s,
        base_geometry_s=atlas.base_mesh_s,
        mesh=atlas.rank_report,
    )
    for opt in atlas.rankings:
        base[f"{opt}_levels"] = atlas.rankings[opt][: max(a.sizes)].tolist()
    atomic_json(a.out / "atlas.json", base)
    event("pnwo_atlas", scale=a.scale, build_s=atlas.build_s, **atlas.rank_report)
    results = {}
    train = dict(list(train.items())[: a.train_groups])
    if a.val_groups:
        val = dict(list(val.items())[: a.val_groups])
    for fold, groups in (("validation", val), ("train", train)):
        path = a.out / fold
        path.mkdir()
        sizes = (
            a.sizes
            if fold == "validation"
            else sorted(set((min(a.sizes), max(a.sizes))))
        )
        focus = "local" if a.local else "adaptive"
        methods = [(focus, size) for size in sizes]
        if a.resolution_baselines and fold == "validation":
            methods += [
                (mode, sizes[min(1, len(sizes) - 1)]) for mode in ("area", "uniform")
            ]
        cases = {}
        for name, (configuration, tags, states, native) in groups.items():
            results[fold] = cases
            scores = {}
            timing = {}
            teacher = {}
            for mode, size in methods:
                label = f"{mode}_{size}"
                packet, audit = pack_group(
                    atlas, states, size, mode, configuration=configuration
                )
                field = physical(packet, classes=True)
                terms = [field[f"o{k}"] for k in range(4)]
                output = sum(terms)
                audit.update(
                    wave_s=rendering(packet, 3),
                    order_energy=[energy_ratio(x, native) for x in terms],
                    vehicle_energy=energy_ratio(
                        sum(field[f"vehicle_{k}"] for k in range(1, 4)), native
                    ),
                    process_peak_RSS_MiB=resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss
                    / 1024.0,
                )
                scores.update(score(tags, native, {label: output}, 7.32e-15))
                timing[label] = audit
                if mode == focus:
                    teacher[str(size)] = output
                    if fold == "validation":
                        np.savez(path / f"{name}-{label}-fields.npz", **field)
                    if size == min(a.sizes):
                        np.savez(path / f"{name}-coarse.npz", **packet)
                event(
                    "pnwo_adaptive_group",
                    fold=fold,
                    group=name,
                    method=label,
                    geometry_s=audit["geometry_s"],
                    wave_s=audit["wave_s"]["median"],
                    orders=audit["orders"],
                )
            np.savez(path / f"{name}-targets.npz", native=native, tags=tags, **teacher)
            cases[name] = dict(scores=scores, timing=timing)
            atomic_json(a.out / "partial.json", results)
    atomic_json(
        a.out / "result.json",
        dict(
            **base,
            elapsed_s=perf_counter() - before,
            details=results,
            aggregate={
                k: aggregate({name: row["scores"] for name, row in v.items()})
                for k, v in results.items()
            },
        ),
    )


if __name__ == "__main__":
    main()
