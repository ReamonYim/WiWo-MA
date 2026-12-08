"""Verify corpus/file provenance and inspect development metadata without decoding test CSI."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from nwt_group_store import sha_file
from pnwo_cst_data import DEFAULT_ROOT, RESULTS, read
from pnwo_dynamic_dataset import inventory, labels
from wiwo_ma.neural_sim_v3.native import write_json


def audit(root):
    plan, folds = inventory(root)
    result = dict(
        plan_sha256=plan["plan_sha256"],
        source_files={},
        folds={},
        test_decoding="sealed during audit and training",
    )
    old = root / "results/cpu-v1"
    for kind in ("frozen.json", "test.json", "live-cpu.json"):
        result["source_files"][kind] = sha_file(old / kind)
    for kind in ("test.json", "live-cpu.json"):
        if read(old / kind)["frozen_sha256"] != result["source_files"]["frozen.json"]:
            raise ValueError("Historical baseline provenance changed")
    roads = {}
    seen_routes = set()
    for name, (archive, digest, tasks) in folds.items():
        if sha_file(archive) != digest:
            raise ValueError("Merged native archive changed")
        routes = {task["route_id"] for task in tasks}
        if seen_routes & routes:
            raise ValueError("Route leaks across folds")
        seen_routes.update(routes)
        for task in tasks:
            road = task["route_family"]
            if roads.setdefault(road, name) != name:
                raise ValueError("Road family leaks across folds")
        labels(root, name, digest, tasks)
        signed = {
            p.name: sha_file(p) for p in sorted((root / "labels" / name).glob("*.json"))
        }
        result["folds"][name] = dict(
            states=3 * len(tasks),
            groups=len(tasks),
            routes=sorted(routes),
            h5_sha256=digest,
            label_sha256=signed,
        )
    with h5py.File(folds["train"][0]) as source:
        group = source[next(iter(source))]
        node = group["control"]
        import json

        cfg = json.loads(group.attrs["config"])
        state = json.loads(node["physical_json"].asstr()[()])
        table = node["path_tables"]["0"]
        fields = (
            "coefficient",
            "delay_s",
            "vertices",
            "object_ids",
            "primitive_ids",
            "interaction_types",
            "source_positions",
            "target_positions",
        )
        xyz = np.asarray(state["tx_port_positions"]).reshape(16, 4, 3)
        result.update(
            CSI=dict(shape=list(node["H"].shape), dtype=str(node["H"].dtype)),
            CIR_sample={
                name: [list(table[name].shape), str(table[name].dtype)]
                for name in fields
            },
            radio=cfg["radio"],
            offsets_hz=node["frequency_offsets_hz"][:].tolist(),
            scene=cfg["scene"],
            native_RT=cfg["rt"],
            panel_size_m=cfg["base_stations"][0]["panels"][0]["size_m"],
            array=cfg["base_stations"][0]["panels"][0]["array"],
            panel_port_spans_m=np.linalg.norm(
                xyz[:, :, None] - xyz[:, None, :], axis=-1
            )
            .max(axis=(1, 2))
            .tolist(),
            coordinates=state["coordinate_contract"],
            actor_keys=list(state["actors"][0]),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=RESULTS)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "audit.json"
    inspected = audit(a.native)
    if path.is_file():
        if read(path) != inspected:
            raise ValueError(
                "Existing CST audit differs; inspect the data before reuse"
            )
    else:
        write_json(path, inspected)
    print("Verified frozen inputs and route isolation", path, flush=True)


if __name__ == "__main__":
    main()
