"""Polarimetric high-order transport from real sparse antenna-port solves."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json, digest
from nwt_production import RUN_ROOT
from pnwo_aperture import anchor, decode
from pnwo_geometry import read_groups
from pnwo_spectral_baselines import Spectrum
from pnwo_v2_geometry import angular_operands, stationary
from wiwo_ma.neural_sim.wave import propagation, rotations, unit


def exact(packet, orders):
    if not any(f"o{order}_link" in packet for order in orders):
        inverse = packet["inverse"]
        return np.zeros(
            (
                len(inverse),
                int(packet["dims"][0]),
                inverse.shape[1],
                len(packet["offsets"]),
            ),
            complex,
        )
    fit = Spectrum(dict(packet, tags=np.array([], dtype=str), native=None), orders, 1.0)
    return fit.output(fit.recurrence())


def scalar(operand, order):
    wave = operand["source"]
    for j in range(order):
        if j:
            wave = (operand["transport"][:, j - 1] @ wave[..., None])[..., 0]
        wave = wave * operand["reflection"][:, j]
    return np.sum(operand["receiver"] * wave, axis=-1)


def transport(
    cfg,
    states,
    packet,
    panels,
    sampled,
    full_packet=False,
    *,
    neighbors=0,
    mesh=None,
    share_operands=False,
):
    """Make a geometry-only bank with one transported ray per strict seed identity."""
    tx = np.asarray([s["tx_port_positions"] for s in states], float)
    rx = np.asarray([s["rx_port_positions"] for s in states], float)
    tx_angles = np.asarray([s["tx_port_orientations_rad"] for s in states])
    rx_angles = np.asarray([s["rx_port_orientations_rad"] for s in states])
    if share_operands and (
        not np.all(rx == rx[:1])
        or not np.all(rx_angles == rx_angles[:1])
        or any(str(s["actors"]) != str(states[0]["actors"]) for s in states)
    ):
        raise ValueError("Shared angular operands require one RX/Actor geometry")
    tx_rotation = rotations(tx_angles.reshape(-1, 3)).reshape(*tx.shape[:-1], 3, 3)
    rx_rotation = rotations(rx_angles.reshape(-1, 3)).reshape(*rx.shape[:-1], 3, 3)
    carrier = float(packet["carrier"])
    if neighbors and mesh is None:
        raise ValueError(
            "Cross-panel modes need current finite geometry for validation"
        )
    scene = mesh.scene(states[0]) if neighbors else None
    shape = (len(states), rx.shape[1], tx.shape[1], len(packet["offsets"]))
    selected = sampled.ravel()
    panel_for_port = np.empty(tx.shape[1], int)
    panel_for_port[panels.ravel()] = np.repeat(np.arange(len(panels)), panels.shape[1])
    unknown = np.array(
        [p[~np.isin(p, s)] for p, s in zip(panels, sampled, strict=True)]
    )
    exact_sampled = exact(packet, (2, 3))
    exact_sampled = exact_sampled[:, :, selected] if full_packet else exact_sampled
    full_count = tx.shape[1]
    nr = rx.shape[1]
    half = np.linalg.norm(tx[:, panels[:, 0]] - tx[:, panels[:, -1]], axis=-1)
    centers = tx[:, panels].mean(axis=2)
    carrier_wavelength = 299792458.0 / carrier
    mode_signature = []
    features, index, coefficients, lengths, origins, origin_lengths = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    bounces = []
    borrowed = []
    evaluations = 0
    if share_operands:
        _, tx_pose = np.unique(
            np.concatenate((tx, tx_angles), axis=-1).reshape(-1, 6),
            axis=0,
            return_inverse=True,
        )
        tx_pose = tx_pose.reshape(tx.shape[:2])
    for order in (2, 3):
        prefix = f"o{order}_"
        if prefix + "link" not in packet:
            continue
        user, pose = np.divmod(packet[prefix + "link"], int(packet["dims"][1]))
        ids = packet[prefix + "surface_ids"]
        features0 = packet[prefix + "features"]
        bounce = packet[prefix + "vertices"]
        parent_coeff = scalar(
            {
                k: packet[prefix + k]
                for k in ("source", "transport", "reflection", "receiver")
            },
            order,
        )
        parent_length = packet[prefix + "length"]
        work = []
        for a in range(len(states)):
            mapped = (
                packet["inverse"][a, selected] if full_packet else packet["inverse"][a]
            )
            reverse = np.full(int(packet["dims"][1]), -1, int)
            reverse[mapped] = selected
            rows = np.flatnonzero(reverse[pose] >= 0)
            parents = reverse[pose[rows]]
            panel = panel_for_port[parents]
            allowed = unknown
            if neighbors and unknown.shape[1]:
                distance = np.linalg.norm(
                    centers[a, :, None] - centers[a, None], axis=-1
                )
                nearest = np.argsort(distance, axis=1, kind="stable")[
                    :, 1 : neighbors + 1
                ]
                additional = unknown[nearest].reshape(len(panels), -1)
                scale = np.maximum(half[a, :, None], half[a, nearest])
                near = np.take_along_axis(distance, nearest, axis=1) <= np.maximum(
                    2.5 * scale, 1.0
                )
                additional = np.where(
                    np.repeat(near, unknown.shape[1], axis=1), additional, -1
                )
                allowed = np.concatenate((unknown, additional), axis=1)
            target = allowed[panel].ravel()
            rows = np.repeat(rows, allowed.shape[1])
            parents = np.repeat(parents, allowed.shape[1])
            valid = target >= 0
            target, rows, parents = target[valid], rows[valid], parents[valid]
            if not len(rows):
                continue
            users = user[rows]
            dx = tx[a, target] - tx[a, parents]
            distance = np.linalg.norm(dx, axis=1)
            dest = (a * nr + users) * full_count + target
            # A chain observed at two seed ports must not be counted twice.
            signature = np.column_stack((dest, ids[rows]))
            cross = panel_for_port[parents] != panel_for_port[target]
            rank = np.lexsort((distance, cross))
            _, unique, observed = np.unique(
                signature[rank], axis=0, return_index=True, return_counts=True
            )
            keep = rank[unique]
            rows, parents, target, users, dest, dx, distance = (
                x[keep] for x in (rows, parents, target, users, dest, dx, distance)
            )
            transferred = cross[keep]
            normal = features0[rows, :, 5:8]
            path = np.concatenate(
                (tx[a, target, None], bounce[rows], rx[a, users, None]), axis=1
            )
            remote = np.flatnonzero(transferred)
            if len(remote):
                candidate, finite = stationary(
                    tx[a, target[remote]],
                    rx[a, users[remote]],
                    scene.triangles(ids[rows[remote]]),
                    normal[remote],
                )
                valid = np.flatnonzero(finite)
                for j in range(order + 1):
                    valid = valid[
                        mesh.clear(
                            candidate[valid, j], candidate[valid, j + 1], scene.actor
                        )
                    ]
                accepted = remote[valid]
                path[accepted] = candidate[valid]
                use = ~transferred
                use[accepted] = True
                (
                    rows,
                    parents,
                    target,
                    users,
                    dest,
                    dx,
                    distance,
                    normal,
                    path,
                    observed,
                    transferred,
                ) = (
                    x[use]
                    for x in (
                        rows,
                        parents,
                        target,
                        users,
                        dest,
                        dx,
                        distance,
                        normal,
                        path,
                        observed,
                        transferred,
                    )
                )
            if not len(rows):
                continue
            panel = panel_for_port[parents]
            if share_operands:
                work.append(
                    (
                        rows,
                        tx_pose[a, target],
                        transferred,
                        path,
                        normal,
                        tx_rotation[a, target],
                        rx_rotation[a, users],
                    )
                )
            else:
                operand = angular_operands(
                    path,
                    normal,
                    np.concatenate(
                        (np.expm1(features0[rows, :, :2]), features0[rows, :, 2:4]),
                        axis=-1,
                    ),
                    tx_rotation[a, target],
                    rx_rotation[a, users],
                    cfg,
                )
                coefficients.append(scalar(operand, order))
                lengths.append(operand["length"])
                bounces.append(
                    np.pad(operand["features"], ((0, 0), (0, 3 - order), (0, 0)))
                )
                evaluations += len(rows)
            steer = unit(path[:, 1] - path[:, 0])
            orientation = tx_rotation[a, target, :, 2]
            current_actor = packet[prefix + "actor"][rows]
            actor_distance = (
                np.linalg.norm(
                    bounce[rows, 0] - states[a]["actors"][0]["position_m"], axis=-1
                )
                if states[a]["actors"]
                else np.full(len(rows), 1000.0)
            )
            features.append(
                np.column_stack(
                    (
                        dx / carrier_wavelength,
                        steer,
                        orientation,
                        features0[rows, 0, 4],
                        features0[rows, -1, 4],
                        np.log1p(parent_length[rows]),
                        np.log1p(distance / carrier_wavelength),
                        np.log1p(half[a, panel] / carrier_wavelength),
                        np.log1p(actor_distance),
                        observed / sampled.shape[1],
                        np.full(len(rows), order - 2),
                        current_actor,
                        np.log1p(1000 * np.abs(parent_coeff[rows])),
                    )
                )
            )
            index.append(dest)
            borrowed.append(transferred)
            origins.append(parent_coeff[rows])
            origin_lengths.append(parent_length[rows])
            padded = np.pad(ids[rows], ((0, 0), (0, 3 - order)), constant_values=-1)
            mode_signature.append(
                np.column_stack((dest, np.full(len(dest), order), padded))
            )
        if work:
            row, pose_id, remote, path, normal, source_r, receiver_r = (
                np.concatenate(x) for x in zip(*work, strict=True)
            )
            _, keep, restore = np.unique(
                np.column_stack((row, pose_id, remote)),
                axis=0,
                return_index=True,
                return_inverse=True,
            )
            materials = features0[row[keep], :, :4].copy()
            materials[..., :2] = np.expm1(materials[..., :2])
            operand = angular_operands(
                path[keep],
                normal[keep],
                materials,
                source_r[keep],
                receiver_r[keep],
                cfg,
            )
            coefficients.append(scalar(operand, order)[restore])
            lengths.append(operand["length"][restore])
            bounces.append(
                np.pad(operand["features"][restore], ((0, 0), (0, 3 - order), (0, 0)))
            )
            evaluations += len(keep)
    base = np.zeros(shape, complex)
    base[:, :, selected] = exact_sampled
    if not index:
        return dict(
            features=np.empty((0, 19)),
            row=np.empty(0, int),
            coeff=np.empty(0, complex),
            length=np.empty(0),
            raw_coeff=np.empty(0, complex),
            raw_length=np.empty(0),
            carrier=np.array(carrier),
            offsets=packet["offsets"],
            base=base,
            modes=np.empty((0, 5), int),
            bounces=np.empty((0, 3, 11)),
            borrowed=np.empty(0, bool),
            operand_evaluations=np.array(0),
        )
    arrays = dict(
        features=np.concatenate(features),
        row=np.concatenate(index),
        coeff=np.concatenate(coefficients),
        length=np.concatenate(lengths),
        raw_coeff=np.concatenate(origins),
        raw_length=np.concatenate(origin_lengths),
        carrier=np.array(carrier),
        offsets=packet["offsets"],
        base=base,
        modes=np.concatenate(mode_signature),
        bounces=np.concatenate(bounces),
        borrowed=np.concatenate(borrowed),
        operand_evaluations=np.array(evaluations),
    )
    return arrays


def render(field, gain=None, delay=None, *, raw=False):
    high = field["base"].copy()
    coeff = field["raw_coeff"] if raw else field["coeff"]
    length = field["raw_length"] if raw else field["length"]
    if gain is not None:
        coeff = coeff * gain
    if delay is not None:
        length = length + delay
    offsets, carrier = field["offsets"], field["carrier"]
    contribution = coeff * propagation(length, carrier, offsets[:1])[:, 0]
    twiddle = np.exp(-2j * np.pi * length * (offsets[1] - offsets[0]) / 299792458.0)
    index = field["row"]
    out = high.reshape(-1, high.shape[-1])
    for i in range(out.shape[-1]):
        out[:, i] += np.bincount(index, weights=contribution.real, minlength=len(out))
        out[:, i] += 1j * np.bincount(
            index, weights=contribution.imag, minlength=len(out)
        )
        contribution *= twiddle
    return high


def mode_coverage(packet, mode_signature, sampled):
    """Compare all transported strict identities with the dense field's unsampled ports."""
    nr, npos = packet["dims"]
    nt = packet["inverse"].shape[1]
    chosen = set(sampled.ravel())
    actual = set()
    for order in (2, 3):
        p = f"o{order}_"
        if p + "link" not in packet:
            continue
        rx, pose = np.divmod(packet[p + "link"], npos)
        surfaces = np.pad(
            packet[p + "surface_ids"], ((0, 0), (0, 3 - order)), constant_values=-1
        )
        for a, positions in enumerate(packet["inverse"]):
            reverse = {k: i for i, k in enumerate(positions) if i not in chosen}
            actual.update(
                ((a * nr + i) * nt + reverse[j], order, *word)
                for i, j, word in zip(rx, pose, surfaces, strict=True)
                if j in reverse
            )
    candidates = set(map(tuple, mode_signature))
    return dict(
        dense=len(actual),
        proposed=len(candidates),
        matched=len(actual & candidates),
        missing=len(actual - candidates),
        additional=len(candidates - actual),
    )


def packed_methods(high, phase, panels, sampled, svd, ridge):
    readings = high[:, :, sampled.ravel()]
    fixed = np.full_like(svd, 1 / sampled.shape[1])
    for i in range(len(panels)):
        fixed[i, :, np.searchsorted(panels[i], sampled[i])] = np.eye(sampled.shape[1])
    return {
        k: decode(readings, phase, panels, sampled, v)
        for k, v in (
            ("spatial_interpolation", fixed),
            ("modal_SVD", svd),
            ("modal_ridge", ridge),
        )
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-study", type=Path, required=True)
    p.add_argument("--validation-study", type=Path, required=True)
    p.add_argument("--ports", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with np.load(a.ports, allow_pickle=False) as f:
        panels, sampled, svd, ridge = (
            f[k] for k in ("panels", "selected", "svd", "learned")
        )
    meta = {}
    for split, directory in (
        ("train", a.train_study),
        ("validation", a.validation_study),
    ):
        groups, sha = read_groups(RUN_ROOT, "full64", split, with_channels=False)
        for source in sorted((directory / split).glob("*.npz")):
            cfg, tags, states, _ = groups[source.stem]
            with np.load(source, allow_pickle=False) as f:
                packet = {
                    k: f[k] for k in f.files if k != "native" or split == "validation"
                }
            if packet["tags"].tolist() != tags:
                raise ValueError("Physical archive state order differs")
            start = perf_counter()
            path = transport(cfg, states, packet, panels, sampled, full_packet=True)
            prepare_s = perf_counter() - start
            high = exact(packet, (2, 3))
            low = exact(packet, (0, 1))
            phase = anchor(states, packet["carrier"], packet["offsets"])
            output = a.out / f"{split}-{source.stem}.npz"
            additional = dict(tags=packet["tags"], high=high, low=low)
            if split == "validation":
                additional.update(
                    native=packet["native"],
                    **packed_methods(high, phase, panels, sampled, svd, ridge),
                )
            np.savez(output, **path, **additional)
            meta[output.name] = dict(
                path_rows=len(path["row"]),
                archive_sha256=digest(source),
                output_sha256=digest(output),
                seconds=prepare_s,
                frozen_fold=sha,
                high_order_support=mode_coverage(packet, path["modes"], sampled),
            )
            print(output.name, path["features"].shape, prepare_s, flush=True)
    atomic_json(
        a.out / "pack.json",
        dict(
            groups=meta,
            measured_high_order_ports=sampled.tolist(),
            physical_phase="Exact passband phase of finite seed chain with retargeted first leg",
            validation_fidelity="Dense high-resolution finite geometry and separately raw engineering RT",
        ),
    )


if __name__ == "__main__":
    main()
