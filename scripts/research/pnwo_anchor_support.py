"""Oracle that receives native surface identities and recomputes wave coefficients."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from nwt_group_store import sha_file, table_dict
from nwt_native_support import ACTOR_PREFIX, SpecularFaces
from pnwo_anchor_data import CLASSES, STUDY, fields
from pnwo_anchor_kernels import ratio
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, MEMBERS, DynamicScenes
from pnwo_dynamic_dataset import DEFAULT_HIT, inventory
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import keyed_rows, reconstruct
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import frequency_offsets

C = 299792458.0


def category(faces):
    if not faces:
        return 0
    actor = [face[0].startswith(ACTOR_PREFIX) for face in faces]
    return 2 if all(actor) else (3 if any(actor) else 1)


def analyze(a):
    _, folds = inventory(DEFAULT_ROOT)
    archive, expected, items = folds["validation"]
    if sha_file(archive) != expected:
        raise ValueError("Unexpected native archive")
    item = next(i for i in items if i["id"] == a.group)
    start = perf_counter()
    scenes = DynamicScenes(ASSETS, "full64")
    cfg = scenes.configuration(item)
    mesh = Mesh(cfg, FirstHit(a.first_hit), "full64")
    catalog = SpecularFaces(cfg, ASSETS)
    setup = perf_counter() - start
    f = frequency_offsets(cfg)
    out = dict(
        scope="diagnostic native support oracle; one physical evaluation per unique ordered primitive identity",
        group=a.group,
        event=item["event"],
        expected_h5_sha256=expected,
        mesh_build_s=setup,
        states={},
    )
    errors = []
    with h5py.File(archive) as h:
        for arm in MEMBERS:
            start = perf_counter()
            node = h[item["id"]][arm]
            state = json.loads(node["physical_json"].asstr()[()])
            tabs = [table_dict(t) for t in node["path_tables"].values()]
            keys = keyed_rows(tabs)
            # Predictions only get identities: native delay and coefficient
            # arrays stay on the diagnostic side of this boundary.
            certified = reconstruct(tuple(keys), state, cfg, catalog, mesh, f)
            target, _ = fields(tabs, f)
            estimate = np.zeros_like(target, dtype=np.complex128)
            count = [Counter() for _ in CLASSES]
            for key, native_rows in keys.items():
                u, _, tx = key[0]
                j = category(key[1])
                count[j]["native_identities"] += 1
                count[j]["native_records"] += len(native_rows)
                count[j]["multi_record_identities"] += len(native_rows) > 1
                if key not in certified:
                    continue
                rec = certified[key]
                estimate[j, u, tx] += rec["coeff"] * np.exp(
                    -2j * np.pi * f * rec["length"] / C
                )
                count[j]["solved_identities"] += 1
            y = node["H"][:, 0]
            summed = estimate.sum(0)
            out["states"][arm] = dict(
                CSI=ratio(summed, y),
                seconds=perf_counter() - start,
                kind={
                    k: dict(count[j], NMSE=ratio(estimate[j], target[j]))
                    for j, k in enumerate(CLASSES)
                },
            )
            errors.append((summed, y))
            print(arm, out["states"][arm]["CSI"], flush=True)
    out["Delta_H"] = {
        arm: ratio(h - errors[0][0], y - errors[0][1])
        for arm, (h, y) in zip(MEMBERS[1:], errors[1:], strict=True)
    }
    write_json(a.out, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--group", default="route-04-frame-03")
    p.add_argument("--first-hit", type=Path, default=DEFAULT_HIT)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    analyze(a)


if __name__ == "__main__":
    main()
