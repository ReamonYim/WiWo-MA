"""Compile finite mesh support and exact endpoint visibility without reading rays."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from nwt_accel_pipeline import atomic_json, digest, event
from nwt_accelerated import digest_folds, read
from nwt_corpus import Scenes
from nwt_mechanics_fast import BranchWorld
from nwt_production import BASE, RUN_ROOT, read_schedule
from nwt_transport_study import SceneSupport
from wiwo_ma.neural_sim.wave import rotations, unit
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v2.visibility import CompiledVisibility
from wiwo_ma.neural_sim_v3.vehicle import part_materials
from wiwo_ma.platform.config import ROOT, fingerprint, frequency_offsets
from wiwo_ma.platform.physics import constrained_target


def mesh_frame(triangles, viewpoint):
    x, y, z = np.moveaxis(triangles, 1, 0)
    cross = np.cross(y - x, z - x)
    p = triangles.mean(1)
    u = unit(y - x)
    n = unit(cross)
    n *= np.where(np.sum(n * (viewpoint - p), axis=1) >= 0, 1.0, -1.0)[:, None]
    frame = np.stack((u, np.cross(n, u), n), axis=-1)
    return p, frame, np.linalg.norm(cross, axis=1) / 2


def geometry_samples(geometry, controls, count):
    """Place local quadrature support near train geometries, never near labelled hits."""
    probes = []
    for state in controls:
        tx = np.asarray(state["tx_port_positions"]).mean(0)
        rx = np.asarray(state["rx_port_positions"])
        rx = rx[np.linspace(0, len(rx) - 1, min(6, len(rx)), dtype=int)]
        for s in (0.25, 0.5, 0.75):
            mid = (1 - s) * tx + s * rx
            ground = mid.copy()
            ground[:, 2] = np.minimum(tx[2], rx[:, 2]) - 0.85
            probes.extend(
                np.concatenate(
                    [
                        ground,
                        mid + [-3, 0, 0],
                        mid + [3, 0, 0],
                        mid + [0, -3, 0],
                        mid + [0, 3, 0],
                    ]
                )
            )
    points = np.array(probes)
    ids = np.unique(geometry.surface_index.query(points, k=10)[1])
    if count > len(ids):
        raise ValueError(
            f"Requested {count} patches from {len(ids)} available mesh triangles"
        )
    cand = geometry.triangles[ids].mean(1)
    separation = np.full(len(ids), np.inf)
    distance = np.full(len(points), np.inf)
    ranking = []
    # Farthest uncovered probe first, with a diversity penalty on the mesh.
    for i in range(count):
        probe = points[len(points) // 2] if i == 0 else points[np.argmax(distance)]
        score = np.linalg.norm(cand - probe, axis=1) + np.where(
            separation < 0.8, 10.0, 0.0
        )
        score[ranking] = np.inf
        j = int(np.argmin(score))
        ranking.append(j)
        distance = np.minimum(distance, np.linalg.norm(points - cand[j], axis=1))
        separation = np.minimum(separation, np.linalg.norm(cand - cand[j], axis=1))
    return ids[ranking]


class Scene:
    def __init__(self, cfg, controls, static_count, actor_count):
        start = perf_counter()
        support = SceneSupport(cfg)
        self.static = support.static
        self.cfg = cfg
        self.carrier = cfg["radio"]["carrier_hz"]
        self.vehicle = Vehicle(BASE / "town-assets/vehicle-receipt.json")
        library = ROOT / "artifacts/neural_sim_v2/libvisibility.so"
        self.actor = (
            CompiledVisibility(self.vehicle.local_bvh, library)
            if library.is_file()
            else self.vehicle.local_bvh
        )
        self.static_count = static_count
        self.actor_count = actor_count
        indices = geometry_samples(support.geom, controls, static_count)
        center = np.mean(
            [np.asarray(x["tx_port_positions"]).mean(0) for x in controls], axis=0
        )
        p, frame, area = mesh_frame(support.geom.triangles[indices], center)
        self.static_ids = indices.tolist()
        self.static_p = p
        self.static_frame = frame
        self.static_mat = support.geom.surface_material[indices]
        receipt = read(BASE / "town-assets/vehicle-receipt.json")
        table = part_materials(receipt, self.carrier, "nominal")
        materials = [
            table[
                row["input_mesh"]
                .removeprefix(receipt["car"] + "_LOD0-")
                .removesuffix(".ply")
            ]
            for row in receipt["parts"]
        ]
        actor_tri = []
        actor_mat = []
        for (vertices, tri, _), mat in zip(self.vehicle.parts, materials, strict=True):
            faces = vertices[tri]
            lengths = np.linalg.norm(
                np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1
            )
            j = lengths.argsort()[-max(1, actor_count) :]
            actor_tri.extend(faces[j])
            actor_mat.extend(
                [
                    [
                        mat["relative_permittivity"],
                        mat["conductivity_S_per_m"],
                        mat["thickness_m"],
                        0.0,
                    ]
                ]
                * len(j)
            )
        tri = np.asarray(actor_tri)
        # Spatial diversity over the surface assembly, not a native path shortlist.
        centers = tri.mean(1)
        select = [int(np.argmax(centers[:, 2]))]
        for _ in range(1, actor_count):
            distances = np.linalg.norm(centers[:, None] - centers[select], axis=-1).min(
                1
            )
            distances[select] = -1
            select.append(int(np.argmax(distances)))
        self.actor_p, self.actor_frame, actor_area = mesh_frame(
            tri[select], np.zeros(3)
        )
        self.actor_frame[:, :, 1:] *= -1  # local outward normal, right-handed tangents
        self.actor_mat = np.asarray(actor_mat)[select]
        # Freeze the bounded local aperture around each quadrature point.
        self.area = np.minimum(np.r_[area, actor_area], 0.04)
        self.static_edges = self.clear(self.static_p[:, None], self.static_p[None, :])
        self.build_s = perf_counter() - start

    def clear(self, a, b, actor=None, base=None):
        a, b = (
            np.ascontiguousarray(x, dtype=np.float64) for x in np.broadcast_arrays(a, b)
        )
        s, t = a.reshape(-1, 3), b.reshape(-1, 3)
        delta = t - s
        d = np.linalg.norm(delta, axis=1)
        admitted = (d > 1e-5) if base is None else np.asarray(base).reshape(-1).copy()
        found = np.flatnonzero(admitted)
        if len(found):
            # Open segments exclude the known surface endpoints, as for the
            # platform BVH. This tiny offset is not a visibility certificate.
            q = delta[found] / d[found, None] * 5e-5
            left, right = s[found] + q, t[found] - q
            if base is None:
                admitted[found] = ~self.static.blocked(left, right)
            if actor is not None:
                r = np.asarray(actor["rotation_matrix"], dtype=np.float64)
                c = np.asarray(actor["position_m"], dtype=np.float64)
                admitted[found] &= ~self.actor.blocked((left - c) @ r, (right - c) @ r)
        return admitted.reshape(a.shape[:-1])

    def group(self, states):
        """One shared environment, with exact reuse only for unchanged endpoints."""
        start = perf_counter()
        first = states[0]
        if len(first["actors"]) > 1:
            raise ValueError("This prototype compiles one dynamic vehicle mesh")
        a = first["actors"][0] if first["actors"] else None
        rx = np.asarray(first["rx_port_positions"], dtype=np.float64)
        rx_angles = np.asarray(first["rx_port_orientations_rad"], dtype=np.float64)
        for row in states:
            if not np.array_equal(rx, row["rx_port_positions"]) or not np.array_equal(
                rx_angles, row["rx_port_orientations_rad"]
            ):
                raise ValueError("A shared RX block requires identical physical RX")
            if json.dumps(
                row["actors"], default=lambda x: np.asarray(x).tolist(), sort_keys=True
            ) != json.dumps(
                first["actors"],
                default=lambda x: np.asarray(x).tolist(),
                sort_keys=True,
            ):
                raise ValueError("A shared environment requires identical Actor state")
        if a:
            r = np.asarray(a["rotation_matrix"], dtype=np.float64)
            ap = self.actor_p @ r.T + np.asarray(a["position_m"], dtype=np.float64)
            frames = r @ self.actor_frame
        else:
            ap, frames = self.actor_p, self.actor_frame
        p = np.concatenate((self.static_p, ap))
        frame = np.concatenate((self.static_frame, frames))
        n = self.static_count
        edge = np.zeros((len(p), len(p)), bool)
        edge[:n, :n] = self.clear(p[:n, None], p[None, :n], a, base=self.static_edges)
        if a:
            edge[n:, :] = self.clear(p[n:, None], p[None, :], a)
            edge[:n, n:] = edge[n:, :n].T
        rmask = self.clear(p[:, None], rx[None, :], a)
        if a is None:
            rmask[n:] = False
        tx = np.array([x["tx_port_positions"] for x in states], dtype=np.float64)
        flat, back = np.unique(tx.reshape(-1, 3), axis=0, return_inverse=True)
        tmask = self.clear(p[:, None], flat[None, :], a)
        if a is None:
            tmask[n:] = False
        los = self.clear(rx[:, None], flat[None, :], a)
        pmat = np.concatenate((self.static_mat, self.actor_mat))
        tmask = tmask[:, back].reshape(len(p), *tx.shape[:2]).transpose(1, 0, 2)
        los = los[:, back].reshape(len(rx), *tx.shape[:2]).transpose(1, 0, 2)
        return dict(
            p=p,
            frame=frame,
            area=self.area,
            material=pmat,
            edge=edge,
            rmask=rmask,
            tmask=tmask,
            los=los,
            tx=tx,
            rx=rx,
            tx_rot=rotations(
                np.array(
                    [x["tx_port_orientations_rad"] for x in states], dtype=np.float64
                )
            ),
            rx_rot=rotations(rx_angles),
            frequency=frequency_offsets(self.cfg) + self.carrier,
            actor_nodes=np.arange(len(p)) >= n,
        ), perf_counter() - start


def read_groups(root, scale, fold, *, with_channels=True):
    path = root / "merged" / scale / fold / "native.h5"
    receipt = read(path.parent / "run.json")
    if digest(path) != receipt["merged_h5_sha256"]:
        raise ValueError(f"Frozen fold differs from release: {path}")
    result = {}
    with h5py.File(path, "r") as h:
        if h.attrs["split"] != fold or not h.attrs["complete"]:
            raise ValueError("Wrong fold")
        for name, g in h.items():
            cfg = json.loads(g.attrs["config"])
            fid = fingerprint(cfg)
            tags = ["control", *(k for k in g if k != "control")]
            states = [json.loads(g[tag]["physical_json"].asstr()[()]) for tag in tags]
            if any(r["configuration_sha256"] != fid for r in states):
                raise ValueError("Physical-state configuration mismatch")
            # Access only physical-state metadata and CSI. No CIR, path tables or test data.
            h = np.stack([g[tag]["H"][:, 0] for tag in tags]) if with_channels else None
            result[name] = (cfg, tags, states, h)
    return result, receipt["merged_h5_sha256"]


def write_group(folder, name, scene, tags, states, h=None, extra=None):
    scene_data, t = scene.group(states)
    meta = dict(tags=tags, group=name, geometry_s=t, **(extra or {}))
    if h is not None:
        scene_data["h"] = h
    np.savez(folder / f"{name}.npz", **scene_data)
    return meta


def legal_context(scale, group, cfg):
    scene = Scenes(BASE / "town-assets", scale)
    item = next(
        x["item"]
        for x in read_schedule()["tasks"]
        if x["scale"] == scale
        and x["item"]["split"] == "validation"
        and x["item"]["id"] == group
    )
    scene.vehicle.track = scene.track(item["route"], item["route_sha256"])
    return BranchWorld(cfg, scene.vehicle), item["tick"]


def legal_branches(w, cfg, tick, count, action_pool):
    start = perf_counter()
    w.advance_to(max(0.0, (tick - 40) // 10 / 10))
    shared = perf_counter() - start
    snap = w.snapshot()
    panel = cfg["base_stations"][0]["panels"][0]["id"]
    bs = cfg["base_stations"][0]["id"]
    states = []
    seconds = []
    for i in range(count):
        f = (i + 1) / (action_pool + 1)
        start_action = perf_counter()
        w.restore(snap)
        w.submit_many(
            [constrained_target(cfg, bs, panel, [0.001 * f, 0, 0], [0, 0, 0.0005 * f])]
        )
        state = w.advance_to(tick / 100)
        if not all(x["completed"] for x in state["mechanics"]):
            raise ValueError("Physical action did not settle")
        states.append(state)
        seconds.append(perf_counter() - start_action)
        if (i + 1) % 32 == 0:
            event("pnwo_legal_mechanics", completed=i + 1)
    if len({np.asarray(r["tx_port_positions"]).tobytes() for r in states}) != count:
        raise ValueError("Benchmark aliases physical endpoints")
    return states, seconds, shared


def prepare(args):
    start = perf_counter()
    digest_folds(args)
    train, train_sha = read_groups(args.root, args.scale, "train")
    val, val_sha = read_groups(args.root, args.scale, "validation")
    cfg, _, _, _ = next(iter(train.values()))
    support = Scene(
        cfg,
        [row[2][0] for row in train.values()],
        args.static_patches,
        args.actor_patches,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = defaultdict(list)
    for fold, rows in (("train", train), ("validation", val)):
        g = args.out / fold
        g.mkdir()
        for name, (_, tags, states, h) in rows.items():
            metadata[fold].append(write_group(g, name, support, tags, states, h))
        event(
            "pnwo_geometry_fold",
            fold=fold,
            groups=len(rows),
            wall_s=perf_counter() - start,
        )
    if args.batch_sizes:
        group, rows = next(iter(val.items()))
        w, tick = legal_context(args.scale, group, cfg)
        path = args.out / "benchmark"
        path.mkdir()
        # Batches share a single physical snapshot and the same action pool.
        states, seconds, shared = legal_branches(
            w, cfg, tick, max(args.batch_sizes), max(args.batch_sizes)
        )
        for count in args.batch_sizes:
            chosen = states[:count]
            metadata["benchmark"].append(
                write_group(
                    path,
                    f"branches-{count}",
                    support,
                    [str(i) for i in range(count)],
                    chosen,
                    extra=dict(
                        mechanics_s=sum(seconds[:count]), shared_history_s=shared
                    ),
                )
            )
    atomic_json(
        args.out / "manifest.json",
        dict(
            scale=args.scale,
            scope="No path tables and no test fold.",
            splits=dict(train=train_sha, validation=val_sha),
            groups=dict(metadata),
            static_triangle_ids=support.static_ids,
            actor_patches=args.actor_patches,
            carrier=cfg["radio"]["carrier_hz"],
            static_build_s=support.build_s,
            total_prepare_s=perf_counter() - start,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=RUN_ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scale", choices=("full64", "reduced"), default="full64")
    p.add_argument("--static-patches", type=int, default=12)
    p.add_argument("--actor-patches", type=int, default=4)
    p.add_argument("--batch-sizes", type=int, nargs="*", default=[1, 8, 32, 128])
    a = p.parse_args()
    if min(a.static_patches, a.actor_patches, *a.batch_sizes) < 1:
        p.error("Positive support and batch sizes required")
    prepare(a)


if __name__ == "__main__":
    main()
