"""Measure continuity of independently discovered finite modes under actual MA poses."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from nwt_accel_pipeline import atomic_json


def action_modes(packet, action, order):
    prefix = f"o{order}_"
    span = int(packet["dims"][1])
    ports = {int(state): port for port, state in enumerate(packet["inverse"][action])}
    modes = defaultdict(dict)
    for i, link in enumerate(packet[prefix + "link"]):
        rx, tx_state = divmod(int(link), span)
        if tx_state in ports:
            key = (rx, ports[tx_state])
            modes[key][tuple(packet[prefix + "surface_ids"][i])] = i
    return modes


def same_plane_word(points, features, actor, left, right):
    if not np.array_equal(actor[left], actor[right]):
        return False
    dx = points[right] - points[left]
    if np.max(np.linalg.norm(dx, axis=1)) > 0.005:
        return False
    a, b = features[left], features[right]
    return bool(
        np.allclose(a[:, :4], b[:, :4], rtol=1e-8, atol=1e-10)
        and np.all(np.abs(np.sum(a[:, 5:8] * b[:, 5:8], axis=1)) > 1 - 5e-9)
        and np.all(np.abs(np.sum(dx * a[:, 5:8], axis=1)) < 3e-4)
    )


def compare(packet, control, action, order):
    prefix = f"o{order}_"
    points = packet[prefix + "vertices"]
    features = packet[prefix + "features"]
    actor = packet[prefix + "actor_bounces"]
    exact, seams, disappeared, appeared, shifts = 0, 0, 0, 0, []
    for link in control.keys() | action.keys():
        before, after = control.get(link, {}), action.get(link, {})
        paired = before.keys() & after.keys()
        exact += len(paired)
        shifts.extend(
            np.linalg.norm(points[before[k]] - points[after[k]], axis=1).max()
            for k in paired
        )
        removed = [before[k] for k in before.keys() - paired]
        added = [after[k] for k in after.keys() - paired]
        proposals = [
            (a, b)
            for a in removed
            for b in added
            if same_plane_word(points, features, actor, a, b)
        ]
        left = [a for a, _ in proposals]
        right = [b for _, b in proposals]
        confirmed = sum(left.count(a) == right.count(b) == 1 for a, b in proposals)
        seams += confirmed
        disappeared += len(removed) - confirmed
        appeared += len(added) - confirmed
    return dict(
        persistent_exact_primitive=exact,
        unambiguous_same_plane_candidates=seams,
        removed_or_unresolved=disappeared,
        added_or_unresolved=appeared,
        persistent_hit_motion_p95_m=float(np.quantile(shifts, 0.95))
        if shifts
        else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new continuity report")
    with np.load(a.packet, allow_pickle=False) as f:
        packet = {key: f[key] for key in f.files if key != "native"}
    report = {tag: {} for tag in packet["tags"][1:]}
    for order in (1, 2, 3):
        control = action_modes(packet, 0, order)
        for i, tag in enumerate(packet["tags"][1:], 1):
            report[tag][str(order)] = compare(
                packet, control, action_modes(packet, i, order), order
            )
    atomic_json(
        a.out,
        dict(
            source=str(a.packet),
            data="Finite physically solved geometry at all action poses. Native fields unused.",
            seam_scope="Local same-plane candidate with unique assignment, never a global identity merge.",
            actions=report,
        ),
    )


if __name__ == "__main__":
    main()
