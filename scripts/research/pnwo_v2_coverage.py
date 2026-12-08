"""Measure native-hit support and coherent missing terms without training on path labels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import h5py
import numpy as np

from nwt_accel_pipeline import atomic_json
from nwt_accel_physics import aggregate
from nwt_group_store import table_dict
from nwt_native_support import ACTOR_PREFIX, SpecularFaces, file_tables
from nwt_production import BASE, RUN_ROOT
from nwt_transport_study import SceneSupport
from pnwo_evaluate import energy_ratio
from pnwo_v2_geometry import dot
from wiwo_ma.neural_sim.wave import unit


CATEGORIES = ("LOS", "static_1", "static_2", "static_3", "Actor_only", "Actor_static")


def covered(points, triangles):
    keep = np.zeros(len(points), bool)
    miss = np.full(len(points), np.inf)
    if not len(triangles) or not len(points):
        return keep, miss
    start = triangles[:, 0]
    a, b = triangles[:, 1] - start, triangles[:, 2] - start
    n = unit(np.cross(a, b))
    aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
    det = aa * bb - ab * ab
    for start_index in range(0, len(points), 256):
        q = points[start_index : start_index + 256]
        offset = q[:, None, :] - start
        distance = abs(dot(offset, n))
        pa, pb = dot(offset, a), dot(offset, b)
        u = np.divide(
            bb * pa - ab * pb, det, out=np.full_like(pa, -1.0), where=det > 1e-20
        )
        v = np.divide(
            aa * pb - ab * pa, det, out=np.full_like(pb, -1.0), where=det > 1e-20
        )
        extent = (u >= -2e-5) & (v >= -2e-5) & (u + v <= 1.0 + 2e-5)
        keep[start_index : start_index + len(q)] = np.any(
            extent & (distance < 5e-4), axis=1
        )
        miss[start_index : start_index + len(q)] = distance.min(1)
    return keep, miss


def posed_actor(local, state):
    if not state["actors"]:
        return np.empty((0, 3, 3))
    actor = state["actors"][0]
    return local @ np.asarray(actor["rotation_matrix"]).T + np.asarray(
        actor["position_m"]
    )


def old_actor_mesh(catalog, count):
    candidates = []
    for vertices, faces in catalog.local_vehicle.values():
        tris = vertices[faces]
        size = np.linalg.norm(
            np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=-1
        )
        candidates.extend(tris[size.argsort()[-count:]])
    triangles = np.array(candidates)
    xyz = triangles.mean(1)
    chosen = [int(xyz[:, 2].argmax())]
    for _ in range(1, count):
        distance = np.linalg.norm(xyz[:, None] - xyz[chosen], axis=-1).min(1)
        distance[chosen] = -1
        chosen.append(int(distance.argmax()))
    return triangles[chosen]


def native_fields(tables, truth, offsets, versions, radio, reference=None):
    counts = {k: dict.fromkeys(CATEGORIES, 0) for k in ("all", *versions)}
    sums = {
        k: {cls: np.zeros_like(truth, dtype=complex) for cls in CATEGORIES}
        for k in ("all", *versions)
    }
    for tab in tables:
        depth = np.count_nonzero(tab["interaction_types"], axis=1)
        names = json.loads(str(tab["object_map_json"]))
        who = np.array([int(i) for i, n in names.items() if n.startswith(ACTOR_PREFIX)])
        is_car = np.isin(tab["object_ids"], who)
        cls = np.array([f"static_{n}" if n else "LOS" for n in depth], dtype="U16")
        is_vehicle = is_car.any(1)
        all_vehicle = np.sum(is_car, axis=1) == depth
        cls[is_vehicle] = "Actor_static"
        cls[is_vehicle & all_vehicle] = "Actor_only"
        field = tab["coefficient"].astype(complex)[:, None] * np.exp(
            -2j * np.pi * tab["delay_s"][:, None] * offsets
        )
        links = tab["user"] * truth.shape[2] + tab["tx_port"]
        viable = {}
        for name, (static, actor, centroid_policy) in versions.items():
            valid = np.ones(len(depth), bool)
            for i in range(int(depth.max(initial=0))):
                for mask, patches in ((~is_car[:, i], static), (is_car[:, i], actor)):
                    sel = np.flatnonzero((depth > i) & mask)
                    location = tab["vertices"][sel, i]
                    found, _ = covered(location, patches)
                    if centroid_policy and len(patches):
                        close = (
                            np.linalg.norm(
                                location[:, None] - patches.mean(1), axis=-1
                            ).min(1)
                            <= 299792458 / radio["carrier_hz"] / 4
                        )
                        found &= close
                    valid[sel] &= found
            viable[name] = valid
        for name, valid in dict(all=np.ones(len(depth), bool), **viable).items():
            for category in CATEGORIES:
                membership = (cls == category) & valid
                counts[name][category] += int(membership.sum())
                sums[name][category] += aggregate(
                    field[membership], links[membership], truth.shape
                )
    np.testing.assert_allclose(sum(sums["all"].values()), truth, rtol=3e-5, atol=2e-10)
    out = {}
    for name in versions:
        out[name] = {}
        for key in CATEGORIES:
            allowed, native = counts[name][key], counts["all"][key]
            field, full = sums[name][key], sums["all"][key]
            out[name][key] = dict(
                rows=native,
                covered=allowed,
                fraction=allowed / native if native else None,
                native_energy_over_CSI=energy_ratio(full, truth),
                missing_coherent_energy_over_CSI=energy_ratio(full - field, truth),
            )
            if name == reference[0] and native and key in reference[1]:
                out[name][key]["physical_class_NMSE"] = energy_ratio(
                    reference[1][key] - full, full
                )
        out[name]["all_missing_coherent_energy_over_CSI"] = energy_ratio(
            sum(sums["all"].values()) - sum(sums[name].values()), truth
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--physical", type=Path, required=True)
    p.add_argument("--root", type=Path, default=RUN_ROOT)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new output file")
    study = json.loads((a.physical / "result.json").read_text())
    scale = study["scale"]
    with h5py.File(a.root / "merged" / scale / "train/native.h5") as hf:
        cfg = json.loads(next(iter(hf.values())).attrs["config"])
    catalog = SpecularFaces(cfg, BASE / "town-assets")
    mesh = SceneSupport(cfg).geom
    local = np.concatenate([v[t] for v, t in catalog.local_vehicle.values()])
    centroid = json.loads(
        (
            a.physical.parent.parent / "pnwo" / f"{scale}-geometry" / "manifest.json"
        ).read_text()
    )
    old_sta = mesh.triangles[centroid["static_triangle_ids"]]
    old_actor = old_actor_mesh(catalog, centroid["actor_patches"])
    fine_mode = max(
        (
            k
            for k in next(iter(study["details"]["validation"].values()))["timing"]
            if k.startswith("adaptive_")
        ),
        key=lambda key: int(key.split("_")[1]),
    )
    summary = dict(
        v1_static_centroids=old_sta.mean(1).tolist(),
        v1_static_area_m2=(
            np.linalg.norm(
                np.cross(old_sta[:, 1] - old_sta[:, 0], old_sta[:, 2] - old_sta[:, 0]),
                axis=-1,
            )
            / 2
        ).tolist(),
        v1_actor_local_centroids=old_actor.mean(1).tolist(),
        v1_material_vectors=mesh.surface_material[
            centroid["static_triangle_ids"]
        ].tolist(),
        scope="Development path labels only. Triangle coverage is an upper bound over visible ordered chains.",
    )
    rows = {}
    for split in ("train", "validation"):
        with h5py.File(a.root / "merged" / scale / split / "native.h5") as fh:
            for group, result in study["details"][split].items():
                collection = fh[group]
                tags = ["control", *(k for k in collection if k != "control")]
                ids = np.array(result["timing"][fine_mode]["patch_ids"])
                for index, tag in enumerate(tags):
                    frame = collection[tag]
                    if "path_tables" not in frame:
                        continue
                    state = json.loads(frame["physical_json"].asstr()[()])
                    versions = {
                        "v1_finite_upper_bound": (
                            old_sta,
                            posed_actor(old_actor, state),
                            False,
                        ),
                        "v1_centroid_near": (
                            old_sta,
                            posed_actor(old_actor, state),
                            True,
                        ),
                        fine_mode: (
                            mesh.triangles[ids[ids >= 0]],
                            posed_actor(local[-1 - ids[ids < 0]], state),
                            False,
                        ),
                    }
                    fields = {}
                    if split == "validation":
                        with np.load(
                            a.physical / split / f"{group}-{fine_mode}-fields.npz",
                            allow_pickle=False,
                        ) as f:
                            fields = {"LOS": f["o0"][index, :, None]}
                            for k in range(1, 4):
                                fields[f"static_{k}"] = (
                                    f[f"o{k}"] - f[f"vehicle_{k}"]
                                )[index, :, None]
                            fields["Actor_only"] = sum(
                                f[f"vehicle_only_{k}"] for k in range(1, 4)
                            )[index, :, None]
                            fields["Actor_static"] = sum(
                                f[f"vehicle_{k}"] - f[f"vehicle_only_{k}"]
                                for k in range(1, 4)
                            )[index, :, None]
                    rows[f"{split}/{group}/{tag}"] = native_fields(
                        (table_dict(x) for x in frame["path_tables"].values()),
                        frame["H"][:],
                        frame["frequency_offsets_hz"][:],
                        versions,
                        cfg["radio"],
                        (fine_mode, fields),
                    )
    if scale == "full64":
        for name in ("moving", "moving_with_joint_action"):
            cost = BASE / "production-01/cost-gpu-0/full64" / name
            state = json.loads((cost / "physical-state.json").read_text())
            with np.load(cost / "complete_paths/channel.npz", allow_pickle=False) as f:
                versions = {
                    "v1_finite_upper_bound": (
                        old_sta,
                        posed_actor(old_actor, state),
                        False,
                    ),
                    "v1_centroid_near": (old_sta, posed_actor(old_actor, state), True),
                }
                rows[f"cost/{name}"] = native_fields(
                    file_tables(cost / "complete_paths"),
                    f["H"],
                    f["frequency_offsets_hz"],
                    versions,
                    cfg["radio"],
                    ("", {}),
                )
    total = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for key, row in rows.items():
        if key.startswith("cost/"):
            continue
        for method, classes in row.items():
            for category in CATEGORIES:
                total[method][category][0] += classes[category]["covered"]
                total[method][category][1] += classes[category]["rows"]
    summary["coverage"] = {
        method: {
            k: dict(covered=a, rows=b, fraction=a / b if b else None)
            for k, (a, b) in categories.items()
        }
        for method, categories in total.items()
    }
    atomic_json(a.out, dict(summary=summary, frames=rows))


if __name__ == "__main__":
    main()
