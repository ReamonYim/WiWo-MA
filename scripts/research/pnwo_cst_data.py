"""Read admitted RT archives and produce geometry-only inputs plus separate CST targets."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from nwt_group_store import sha_file, table_dict
from nwt_transport_study import SceneSupport
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, MEMBERS
from pnwo_dynamic_dataset import inventory, labels, read_native
from pnwo_v2_geometry import angular_operands
from wiwo_ma.neural_sim.wave import rotations
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.neural_sim_v3.vehicle import part_materials
from wiwo_ma.platform.config import ROOT

C = 299792458.0
BASELINE = DEFAULT_ROOT / "results"
RESULTS = DEFAULT_ROOT.parent / "continuous-operator-v1"


def read(path):
    return json.loads(path.read_text())


def cir_at(tables, offsets):
    """Direct evaluation of the original frozen carrier CIR on an offset grid."""
    out = np.zeros((40, 64, len(offsets)), np.complex128)
    for t in tables:
        h = t["coefficient"].astype(np.complex128)[:, None] * np.exp(
            -2j * np.pi * t["delay_s"].astype(np.float64)[:, None] * offsets
        )
        np.add.at(out, (t["user"], t["tx_port"]), h)
    return out.astype(np.complex64)


class SceneEncoder:
    """Mesh/material queries with no reflected-path discovery or observed CIR."""

    def __init__(self, cfg):
        self.scene = SceneSupport(cfg)
        self.vehicle = Vehicle(ASSETS / "vehicle-receipt.json")
        materials = list(
            part_materials(
                read(ASSETS / "vehicle-receipt.json"),
                cfg["radio"]["carrier_hz"],
                "nominal",
            ).values()
        )
        self.vehicle_material = np.log1p(
            [
                np.median([x["relative_permittivity"] for x in materials]),
                max(x["conductivity_S_per_m"] for x in materials),
            ]
        )
        self.route = None
        self.static_cache = {}

    def static_descriptor(self, bs, rx):
        key = bs.tobytes(), rx.tobytes()
        if self.route == key:
            return self.descriptor
        geom = self.scene.geom
        probes = np.stack((np.broadcast_to(bs, rx.shape), (rx + bs) / 2, rx), axis=1)
        distances, idx = geom.surface_index.query(probes.reshape(-1, 3), k=8)
        tri = geom.triangles[idx]
        n = np.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :])
        n = abs(n / np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-18))
        material = geom.surface_material[idx]
        values = np.concatenate(
            (
                np.log1p(distances)[..., None] / 4,
                n,
                np.log1p(material[..., :2]) / 4,
                material[..., 2:],
            ),
            axis=-1,
        )
        self.descriptor = values.mean(axis=1).reshape(len(rx), -1)
        self.route = key
        self.static_cache.clear()
        return self.descriptor

    def encode(self, cfg, states, previous):
        start = perf_counter()
        rx = np.asarray(states[0]["rx_port_positions"], np.float64)
        bs = np.asarray(states[0]["bs_positions"][0], np.float64)
        actor = states[0]["actors"][0]
        center, ar, velocity, size = (
            np.asarray(actor[k], np.float64)
            for k in ("position_m", "rotation_matrix", "velocity_m_s", "size_m")
        )
        tx = np.array([s["tx_port_positions"] for s in states], dtype=np.float64)
        rtx = rotations(
            np.array([s["tx_port_orientations_rad"] for s in states]).reshape(-1, 3)
        )
        rrx = rotations(np.asarray(states[0]["rx_port_orientations_rad"]))
        arms, ports = tx.shape[:2]
        users = len(rx)
        scene = self.static_descriptor(bs, rx)
        t = states[0]["timestamp"]
        if previous is None:
            temporal = np.zeros(8)
        else:
            t0, prior_p, prior_v = previous
            if t0 >= t:
                raise ValueError("Temporal context must be strictly earlier")
            temporal = np.r_[
                (center - prior_p) / 15, (velocity - prior_v) / 20, t - t0, 1.0
            ]
        history = (t, center, velocity)
        env = np.column_stack(
            (
                np.broadcast_to(bs / 200, rx.shape),
                rx / 250,
                (rx - bs) / 100,
                (rx - center) @ ar / 30,
                np.broadcast_to(
                    np.r_[
                        ((center - bs) @ ar) / 30,
                        velocity @ ar / 20,
                        ar[:, :2].ravel(),
                        size / 5,
                        self.vehicle_material / 6,
                        t / 20,
                    ],
                    (users, 18),
                ),
            )
        )
        geometry = []
        for group in tx:
            key = group.tobytes()
            src = np.broadcast_to(group[None, :, :], (users, ports, 3)).reshape(-1, 3)
            dst = np.broadcast_to(rx[:, None, :], (users, ports, 3)).reshape(-1, 3)
            if key not in self.static_cache:
                # Bound the time-series memo. Online action batches do not grow it indefinitely.
                if len(self.static_cache) >= 48:
                    self.static_cache.clear()
                self.static_cache[key] = self.scene.static.blocked(src, dst)
            static = self.static_cache[key]
            moving = self.vehicle.blocked(src, dst, actor)
            geometry.append(np.column_stack((static, moving)))
        masks = np.stack(geometry).reshape(arms, users, ports, 2)
        dr = rx[None, :, None] - tx[:, None]
        length = np.linalg.norm(dr, axis=-1)
        midpoint = (tx[:, None] + rx[None, :, None]) / 2
        ang = dr / length[..., None]
        broadcast = lambda x: np.broadcast_to(x, (arms, users, ports, x.shape[-1]))
        # Both frames are active physical orientations, represented by two rotation columns.
        local = np.concatenate(
            (
                broadcast((tx - bs)[:, None] / 1.5),
                broadcast((tx - center)[:, None] @ ar / 30),
                (midpoint - center) @ ar / 30,
                ang,
                np.log1p(length)[..., None] / 5,
                broadcast(rtx[..., :2].reshape(arms, ports, 6)[:, None]),
                broadcast(rrx[..., :2].reshape(users, 6)[None, :, None]),
                masks.astype(float),
            ),
            axis=-1,
        )
        # Closed-form single direct term through actual V-polarized endpoint patterns.
        src = broadcast(tx[:, None]).reshape(-1, 3)
        dst = broadcast(rx[None, :, None]).reshape(-1, 3)
        txr = np.broadcast_to(
            rtx.reshape(arms, 1, ports, 3, 3), (arms, users, ports, 3, 3)
        ).reshape(-1, 3, 3)
        rxr = np.broadcast_to(rrx[None, :, None], (arms, users, ports, 3, 3)).reshape(
            -1, 3, 3
        )
        direct = angular_operands(
            np.stack((src, dst), axis=1),
            np.empty((len(src), 0, 3)),
            None,
            txr,
            rxr,
            cfg,
        )
        los = direct["direct"].reshape(length.shape) * ~masks.any(axis=-1)
        radio = cfg["radio"]
        phase = np.exp(
            -2j * np.pi * np.remainder(length / C * radio["carrier_hz"], 1.0)
        )
        scale = C / (4 * np.pi * radio["carrier_hz"] * length)
        packet = dict(
            env=env.astype(np.float32),
            scene=scene.astype(np.float32),
            query=local.astype(np.float32),
            temporal=temporal.astype(np.float32),
            direct=los.astype(np.complex64),
            carrier_factor=(phase * scale).astype(np.complex64),
            delay_s=(length / C).astype(np.float64),
            tx=tx,
            rx=rx,
            actor_speed=float(np.linalg.norm(velocity)),
            timestamp=t,
        )
        return packet, history, perf_counter() - start


def verified_sources(root, out):
    data, folds = inventory(root)
    audit = read(out / "audit.json")
    if audit["plan_sha256"] != data["plan_sha256"]:
        raise ValueError("Audit does not match frozen acquisition")
    if any(folds[s][1] != audit["folds"][s]["h5_sha256"] for s in folds):
        raise ValueError("Audit fold mismatch")
    return data, folds


def build(root, out, stage, frozen=None):
    plan, folds = verified_sources(root, out)
    splits = ("train", "validation") if stage == "dev" else ("test",)
    lock = None
    if stage == "test":
        if frozen is None:
            raise ValueError(
                "A study freeze is required before decoding the native test fold"
            )
        fit = read(frozen)
        if (
            fit["status"] != "frozen"
            or fit["selection_folds"] != ["train", "validation"]
            or fit["data_plan_sha256"] != plan["plan_sha256"]
        ):
            raise ValueError("Incompatible study freeze")
        for name in ("train", "validation"):
            if (
                sha_file(out / "pack" / name / "manifest.json")
                != fit["development_sha256"][name]
            ):
                raise ValueError("Changed development data")
        lock = sha_file(frozen)
    encoder = None
    for split in splits:
        native, ref_hash, frames = folds[split]
        if sha_file(native) != ref_hash:
            raise ValueError("Native fold changed")
        evidence = labels(root, split, ref_hash, frames)
        prior_pack = BASELINE / "geometry/pack" / split
        prior_manifest = read(prior_pack / "manifest.json")
        if prior_manifest["archive_sha256"] != ref_hash:
            raise ValueError("Legacy candidate ablation source is unbound")
        dest = out / "pack" / split
        dest.mkdir(parents=True, exist_ok=True)
        header = dest / "manifest.json"
        if header.is_file():
            prior = read(header)
            if prior["freeze_sha256"] != lock:
                raise ValueError("Use a fresh test pack for a different frozen study")
            continue
        previous = None
        route = None
        checksums = {}
        cert = Counter()
        with h5py.File(native) as h:
            for row in frames:
                gid = row["id"]
                group = h[gid]
                cfg = json.loads(group.attrs["config"])
                if route != row["route_id"]:
                    previous = None
                    route = row["route_id"]
                states = [
                    json.loads(group[arm]["physical_json"].asstr()[()])
                    for arm in MEMBERS
                ]
                if encoder is None:
                    encoder = SceneEncoder(cfg)
                features, previous, encoding_s = encoder.encode(cfg, states, previous)
                candidate_path = prior_pack / f"{gid}.npz"
                if sha_file(candidate_path) != prior_manifest["paths"][gid]:
                    raise ValueError("Candidate ablation cache changed")
                with np.load(candidate_path, allow_pickle=False) as old:
                    counts = np.log1p(old["support_count"].astype(np.float32))
                targets, hits, known, los, offgrid = [], [], [], [], []
                offsets = group[MEMBERS[0]]["frequency_offsets_hz"][:]
                changed = np.linspace(offsets[0], offsets[-1], 95)
                for arm in MEMBERS:
                    node = group[arm]
                    label = evidence.get((gid, arm))
                    target, _, native_los, active, mask, _ = read_native(
                        node, cfg, label
                    )
                    targets.append(target)
                    hits.append(active)
                    known.append(mask)
                    los.append(native_los)
                    if label:
                        cert.update(label["label_counts"])
                    if stage == "test":
                        tables = [table_dict(g) for g in node["path_tables"].values()]
                        offgrid.append(cir_at(tables, changed))
                current = dest / f"{gid}.npz"
                file = current.with_suffix(".tmp")
                with file.open("wb") as stream:
                    np.savez(
                        stream,
                        **features,
                        candidate=counts,
                        H=np.stack(targets),
                        actor_target=np.stack(hits),
                        actor_known=np.stack(known),
                        los_target=np.stack(los),
                        offsets=offsets,
                        route=row["route_id"],
                        step=row["step"],
                        event=row["event"],
                        encoding_s=encoding_s,
                        **(
                            dict(H95=np.stack(offgrid), offsets95=changed)
                            if offgrid
                            else {}
                        ),
                    )
                file.replace(current)
                checksums[gid] = sha_file(current)
                print(split, gid, f"geometry={encoding_s:.4f}s", flush=True)
        write_json(
            header,
            dict(
                plan_sha256=plan["plan_sha256"],
                native_sha256=ref_hash,
                split=split,
                states=3 * len(frames),
                paths=checksums,
                freeze_sha256=lock,
                labels=dict(cert),
                candidate_manifest_sha256=sha_file(prior_pack / "manifest.json"),
                scene_sha256=sha_file(ROOT / cfg["scene"]["xml_path"]),
                vehicle_sha256=sha_file(ASSETS / "vehicle.npz"),
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "test"))
    p.add_argument("--native", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--frozen", type=Path)
    a = p.parse_args()
    build(a.native, a.out, a.stage, a.frozen)


if __name__ == "__main__":
    main()
