"""Read immutable native CIR, audit its coherent components and prepare development anchors."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from nwt_group_store import sha_file, table_dict
from pnwo_dynamic_corpus import DEFAULT_ROOT, MEMBERS
from pnwo_dynamic_dataset import inventory
from wiwo_ma.neural_sim_v3.native import write_json

ROOT = Path(__file__).resolve().parents[2]
STUDY = DEFAULT_ROOT.parent / "physics-anchored-operator-v2"
CST = DEFAULT_ROOT.parent / "continuous-operator-v1"
C = 299792458.0
CLASSES = ("los", "static_reflection", "actor_only", "actor_static_mixed")


def read(path):
    return json.loads(path.read_text())


def classify(table):
    names = json.loads(str(table["object_map_json"]))
    moving = [
        int(key) for key, name in names.items() if name.startswith("nwt_vehicle_")
    ]
    interactions = table["interaction_types"] != 0
    actor = np.isin(table["object_ids"], moving) & interactions
    order = interactions.sum(1)
    kind = np.where(
        order == 0, 0, np.where(~actor.any(1), 1, np.where(actor.sum(1) == order, 2, 3))
    )
    return kind, order


def fields(tables, offsets):
    result = np.zeros((4, 40, 64, len(offsets)), np.complex128)
    rays = []
    for data in tables:
        kind, order = classify(data)
        terms = data["coefficient"].astype(np.complex128)[:, None] * np.exp(
            -2j * np.pi * data["delay_s"].astype(np.float64)[:, None] * offsets
        )
        np.add.at(result, (kind, data["user"], data["tx_port"]), terms)
        select = order > 0
        xyz = (
            data["vertices"][select, 0].astype(np.float64)
            - data["source_positions"][select]
        )
        direction = xyz / np.linalg.norm(xyz, axis=1, keepdims=True).clip(1e-20)
        rays.append(
            dict(
                rx=data["user"][select],
                tx=data["tx_port"][select],
                coeff=data["coefficient"][select],
                delay=data["delay_s"][select],
                direction=direction.astype(np.float32),
                kind=kind[select].astype(np.uint8),
            )
        )
    combined = {k: np.concatenate([a[k] for a in rays]) for k in rays[0]}
    return result.astype(np.complex64), combined


def prepare(a):
    plan, folders = inventory(a.native)
    previous_audit = read(CST / "audit.json")
    if previous_audit["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("CST freeze lineage differs")
    if a.out.resolve().is_relative_to(
        a.native.resolve()
    ) or a.out.resolve().is_relative_to(CST.resolve()):
        raise ValueError("Use a new study directory")
    a.out.mkdir(parents=True, exist_ok=True)
    for split, (archive, expected, items) in folders.items():
        if sha_file(archive) != expected:
            raise ValueError("Native archive checksum failed")
        old = CST / "pack" / split
        old_receipt = read(old / "manifest.json")
        if old_receipt["native_sha256"] != expected:
            raise ValueError("Historical CST geometry does not match the native fold")
        folder = a.out / "pack" / split
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "manifest.json").exists():
            prior = read(folder / "manifest.json")
            if prior["native_sha256"] != expected or prior[
                "producer_sha256"
            ] != sha_file(Path(__file__)):
                raise ValueError("Incompatible existing development pack")
            continue
        ids = {}
        with h5py.File(archive) as h:
            for item in items:
                label = item["id"]
                start = perf_counter()
                group = h[label]
                src = old / f"{label}.npz"
                if sha_file(src) != old_receipt["paths"][label]:
                    raise ValueError(f"Historical geometry pack changed {src}")
                with np.load(src, allow_pickle=False) as packet:
                    keys = (
                        "offsets",
                        "query",
                        "env",
                        "scene",
                        "temporal",
                        "H",
                        "rx",
                        "tx",
                        "delay_s",
                        "carrier_factor",
                        "direct",
                        "timestamp",
                        "actor_speed",
                        "route",
                        "step",
                        "event",
                        "actor_target",
                        "actor_known",
                    )
                    values = {k: packet[k] for k in keys}
                parts = []
                raw = {}
                for index, arm in enumerate(MEMBERS):
                    node = group[arm]
                    old_h = node["H"][:, 0]
                    np.testing.assert_array_equal(old_h, values["H"][index])
                    tables = [table_dict(t) for t in node["path_tables"].values()]
                    sector, rows = fields(tables, values["offsets"])
                    np.testing.assert_allclose(
                        sector.sum(0), old_h, atol=5e-10, rtol=4e-5
                    )
                    parts.append(sector)
                    if split != "train":
                        raw.update({f"{arm}_{k}": v for k, v in rows.items()})
                    state = json.loads(node["physical_json"].asstr()[()])
                    raw[f"{arm}_angles"] = np.asarray(
                        state["tx_port_orientations_rad"], float
                    )
                    if index == 0:
                        raw["actor_position"] = np.asarray(
                            state["actors"][0]["position_m"], float
                        )
                values["components"] = np.stack(parts)
                values["frequency_hz"] = 2.8e9 + values["offsets"]
                values["witness"] = np.array(
                    [item["los_probe"]["rx"], item["los_probe"]["tx"]]
                )
                fname = folder / f"{label}.npz"
                draft = fname.with_suffix(".tmp")
                with draft.open("wb") as f:
                    np.savez(f, **values, **raw)
                draft.replace(fname)
                ids[label] = sha_file(fname)
                print(split, label, f"{perf_counter() - start:.2f}s", flush=True)
        write_json(
            folder / "manifest.json",
            dict(
                split=split,
                protocol="development; legacy test is diagnostic only",
                original_plan_sha256=plan["plan_sha256"],
                native_sha256=expected,
                producer_sha256=sha_file(Path(__file__)),
                geometry_sha256=sha_file(old / "manifest.json"),
                states=3 * len(ids),
                paths=ids,
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=STUDY)
    prepare(p.parse_args())


if __name__ == "__main__":
    main()
