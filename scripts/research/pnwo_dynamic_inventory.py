"""Audit dynamic supervision in the frozen development folds and size a targeted pilot."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from nwt_accel_pipeline import atomic_json
from nwt_group_store import table_dict
from nwt_production import RUN_ROOT
from pnwo_geometry import read_groups


def inventory():
    scopes = {}
    for fold in ("train", "validation"):
        groups, digest = read_groups(RUN_ROOT, "full64", fold, with_channels=False)
        target = RUN_ROOT / "merged/full64" / fold / "native.h5"
        result = {}
        with h5py.File(target, "r") as archive:
            for key, (_, _, states, _) in groups.items():
                poses = {
                    (
                        s["timestamp"],
                        tuple(
                            (
                                tuple(a["position_m"]),
                                tuple(np.ravel(a["rotation_matrix"])),
                            )
                            for a in s["actors"]
                        ),
                    )
                    for s in states
                }
                observed = {}
                for tag, node in archive[key].items():
                    if "path_tables" not in node:
                        continue
                    count = 0
                    for table in node["path_tables"].values():
                        t = table_dict(table)
                        names = json.loads(str(t["object_map_json"]))
                        objects = [
                            int(i)
                            for i, label in names.items()
                            if "nwt_vehicle" in label
                        ]
                        actor = (t["interaction_types"] != 0) & np.isin(
                            t["object_ids"], objects
                        )
                        count += int(actor.any(1).sum())
                    observed[tag] = count
                result[key] = dict(
                    states=len(states),
                    unique_actor_time=len(poses),
                    actor_records_by_labeled_state=observed,
                )
        scopes[fold] = dict(release_sha256=digest, groups=result)
    return scopes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new inventory receipt")
    atomic_json(
        a.out,
        dict(
            scope="Original Full64 train and validation only",
            inventory=inventory(),
            proposed_pilot=dict(
                run_status="not_submitted",
                groups_by_whole_actor_route=dict(train=4, validation=2, test=2),
                pose_steps=[
                    "clear",
                    "pre_entry",
                    "deep_block",
                    "specular_birth",
                    "pre_exit",
                    "recovered",
                ],
                paired_actions=[
                    "control",
                    "joint_translation_yaw",
                    "opposite_joint_translation_yaw",
                ],
                full64_states=144,
                raw_policy="Frozen 100K engineering protocol, complete original CIR, no remapping of duplicate records",
                masks=[
                    "Actor-present and clear-leg twins where the environment is held fixed",
                    "Physical certificates per ordered finite chain and state",
                    "Birth/death/blocked labels only when visible support is independently resolved",
                    "Continuous pose and paired action deltas within each trajectory",
                ],
                full_budget_release_gate=[
                    "Independent dynamic trajectory recall and calibrated uncertainty",
                    "MRT regret and phase P95 no worse than deterministic transport at matched runtime",
                    "Monotone performance under 1/2/3/4 measured ports and no training/test route overlap",
                ],
            ),
        ),
    )


if __name__ == "__main__":
    main()
