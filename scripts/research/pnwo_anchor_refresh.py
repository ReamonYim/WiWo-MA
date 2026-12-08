"""Replay a causal, geometry-triggered sparse anchor refresh policy."""

import argparse
from pathlib import Path

import numpy as np

from pnwo_anchor_data import STUDY
from pnwo_anchor_kernels import (
    allocate_measured,
    anchor_ports,
    arm_record,
    describe,
    optional_exact_anchors,
    path_transport,
    read_stack,
    selection,
)
from wiwo_ma.neural_sim_v3.native import write_json


def policy(frames, threshold):
    ports = anchor_ports(2)
    unseen = np.setdiff1d(np.arange(64), ports)
    active = {}
    details = []
    for d in frames:
        route = str(d["route"])
        t = float(d["timestamp"])
        position = d["actor_position"]
        mask = d["query"][0, ..., -1] > 0.5
        older = active.get(route)
        motion = (
            None
            if older is None
            else float(np.linalg.norm(position - older["position"]))
        )
        changed_los = older is not None and bool(np.any(mask != older["mask"]))
        refreshed = older is None or motion >= threshold or changed_los
        if older is not None and t <= older["t"]:
            raise ValueError("Anchor sequence is not causal")
        if refreshed:
            captured = arm_record(d, 0, with_rays=True)
            sparse = allocate_measured(
                captured, ports, np.isin(captured["rays"]["tx"], ports)
            )
            active[route] = dict(
                position=position.copy(), mask=mask.copy(), t=t, sparse=sparse
            )
        sample = active[route]["sparse"]
        pred = []
        for arm in range(3):
            q = arm_record(d, arm)
            del q["total"]
            h = q["direct"][..., None] * q["factor"] + path_transport(
                sample, q, 2, d["offsets"]
            )
            h = optional_exact_anchors(h, sample["measured"], ports, sample, q)
            pred.append(h)
        details.append(
            dict(
                route=route,
                step=int(d["step"]),
                event=str(d["event"]),
                refreshed=bool(refreshed),
                age_s=t - active[route]["t"],
                motion_m=motion,
                actor_changed_LOS=changed_los,
                **selection(d["H"], np.stack(pred), unseen),
            )
        )
    return dict(
        capture_count=sum(r["refreshed"] for r in details),
        CSI=describe([v for r in details for v in r["full_CSI"]]),
        Delta_H=describe([v for r in details for v in r["Delta_H"]]),
        regret=describe([r["native_mrt_regret"] for r in details]),
        deployed_rate=describe([r["deployed_mrt_rate"] for r in details]),
        rows=details,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=STUDY)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    frames, _ = read_stack(a.study, "validation")
    write_json(
        a.out,
        dict(
            scope="Causal validation replay; archived sparse captures, no measured sparse acquisition latency",
            controls=len(frames),
            thresholds_m={str(x): policy(frames, x) for x in (0.25, 0.5, 1.0, 2.0)},
        ),
    )


if __name__ == "__main__":
    main()
