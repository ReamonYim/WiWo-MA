"""Audit the frozen native corpus and build label-free geometry before joining targets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from nwt_group_store import sha_file, table_dict
from nwt_production import available_tasks
from pnwo_dynamic_corpus import DEFAULT_ROOT, MEMBERS, schedule
from pnwo_dynamic_geometry import prepare_actions
from pnwo_dynamic_labels import NEGATIVE, POSITIVE, UNKNOWN, is_actor, reduced_fields
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import keyed_rows
from pnwo_local_modes import LocalModes
from pnwo_spatial_transport import exact
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.polarized_paths import reconstruct_cfr

FOLDS = ("train", "validation", "test")
DEFAULT_HIT = DEFAULT_ROOT.parent / (
    "corpus-504/accelerated/physics-study/pnwo-high-order/mesh-2048/first-hit.so"
)
PACK_SCHEMA = "dynamic-wave-packet-v1"
MODEL_KEYS = (
    "link",
    "length",
    "source",
    "receiver",
    "transport",
    "reflection",
    "features",
    "actor_bounces",
)


def inventory(root):
    data = schedule(root / "plan.json")
    manifest = json.loads((root / "merged/manifest.json").read_text())
    if manifest["plan_sha256"] != data["plan_sha256"] or (
        manifest["states"],
        manifest["groups"],
        manifest["path_states"],
    ) != (144, 48, 144):
        raise ValueError("Incomplete corpus manifest")
    folds = {}
    for name in FOLDS:
        rows = [t["item"] for t in data["tasks"] if t["item"]["split"] == name]
        parent = root / "merged/full64" / name
        receipt = json.loads((parent / "run.json").read_text())
        if manifest["folds"][name] != receipt or receipt["groups"] != [
            r["id"] for r in rows
        ]:
            raise ValueError("Fold receipt differs from merged manifest or plan")
        folds[name] = (parent / "native.h5", receipt["merged_h5_sha256"], rows)
    return data, folds


def labels(root, split, digest, frames):
    if split == "test":
        return {}
    out = {}
    label_source = sha_file(Path(__file__).with_name("pnwo_dynamic_labels.py"))
    for route in sorted({x["route_id"] for x in frames}):
        path = root / "labels" / split / f"{route}.json"
        data = json.loads(path.read_text())
        if (
            data["source_sha256"],
            data["fold"],
            data["route_id"],
            data["script_sha256"],
        ) != (digest, split, route, label_source):
            raise ValueError(f"Unbound physical label archive {path}")
        route_frames = [x for x in frames if x["route_id"] == route]
        for arm in MEMBERS:
            for step, signed in zip(route_frames, data["arms"][arm], strict=True):
                if (signed["id"], signed["event"], round(signed["time_s"] * 100)) != (
                    step["id"],
                    step["event"],
                    step["tick"],
                ):
                    raise ValueError(
                        f"Physical label timeline differs from plan {path}"
                    )
                out[step["id"], arm] = signed
    return out


def read_native(node, cfg, label):
    tables = [
        table_dict(t)
        for _, t in sorted(node["path_tables"].items(), key=lambda item: int(item[0]))
    ]
    h = node["H"][:]
    if not np.any(h):
        raise ValueError("Empty native Full64 field")
    rebuilt = reconstruct_cfr(tables, cfg)
    np.testing.assert_allclose(rebuilt, h, atol=2e-10, rtol=3e-5)
    rows = keyed_rows(tables)
    actor, los, counts = reduced_fields(rows, cfg, h.shape)
    certified = {}
    hits = np.zeros((40, 64), bool)
    unknown = np.zeros_like(hits)
    assessed = np.zeros_like(hits)
    if label is not None:
        if label["native_record_counts"] != dict(counts):
            raise ValueError("CIR record counts disagree with the physical labels")
        for path in label["support"]:
            link = tuple(path["link"])
            key = (link, tuple(tuple(x) for x in path["surfaces"]))
            if not is_actor(key) or int(path["raw_records"]) != len(rows.get(key, [])):
                raise ValueError("Certified identity does not match the native archive")
            u, _, t = link
            status = path["label"]
            if status == POSITIVE:
                if not 0 < path["certified_records"] <= len(rows[key]):
                    raise ValueError("Invalid certified record multiplicity")
                hits[u, t] = True
                certified[key] = rows[key]
            elif status == UNKNOWN:
                unknown[u, t] = True
            elif status == NEGATIVE:
                if path["raw_records"] != 0:
                    raise ValueError("Recorded path was marked absent")
                assessed[u, t] = True
            else:
                raise ValueError(f"Unknown certificate {status}")
    else:
        # Held-out evaluation uses explicitly raw-native path evidence.
        certified = {key: val for key, val in rows.items() if is_actor(key)}
        for (u, _, t), _ in certified:
            hits[u, t] = True
        assessed[:] = True
    return (
        h[:, 0],
        actor[:, 0],
        np.any(los[:, 0] != 0, axis=-1),
        hits,
        ((assessed & ~unknown) | hits),
        certified,
    )


def audit(root, out):
    data, folds = inventory(root)
    left, proofs = available_tasks(root, data, deep=True)
    if left or sum(x["path_labeled_states"] for x in proofs) != 144:
        raise ValueError("Unverified source groups")
    summary = {}
    for name, (archive, digest, rows) in folds.items():
        if sha_file(archive) != digest:
            raise ValueError(f"Changed merged fold {archive}")
        by_label = labels(root, name, digest, rows)
        # Test integrity was checked on original committed groups above.
        # Model-facing merged test payload remains unopened until model freeze.
        if name != "test":
            with h5py.File(archive) as h:
                for row in rows:
                    g = h[row["id"]]
                    cfg = json.loads(g.attrs["config"])
                    for arm in MEMBERS:
                        read_native(g[arm], cfg, by_label[row["id"], arm])
        summary[name] = dict(
            states=3 * len(rows),
            groups=len(rows),
            tracks=sorted({row["route_id"] for row in rows}),
            h5_sha256=digest,
            bound_physical_labels=len(by_label),
        )
    write_json(
        out / "audit.json",
        dict(
            groups=48,
            states=144,
            path_states=144,
            plan_sha256=data["plan_sha256"],
            folds=summary,
        ),
    )


def subset_actor(packet, *, maximum_order=3):
    result = {key: packet[key] for key in ("inverse", "dims", "offsets", "carrier")}
    for order in range(1, maximum_order + 1):
        prefix = f"o{order}_"
        include = packet.get(prefix + "actor")
        if include is not None and include.any():
            result.update({prefix + k: packet[prefix + k][include] for k in MODEL_KEYS})
    return result


def support_maps(packet):
    users, ports = map(int, packet["dims"])
    inv = packet["inverse"]
    counts = np.zeros(users * ports, np.int32)
    direct = np.zeros_like(counts)
    direct[packet["o0_link"]] = 1
    for order in range(1, 4):
        key = f"o{order}_link"
        if key in packet:
            np.add.at(counts, packet[key][packet[f"o{order}_actor"]], 1)

    def expand(a):
        return a.reshape(users, ports)[:, inv].transpose(1, 0, 2)

    return expand(counts), expand(direct)


def data_features(packet, states, counts, direct):
    """Position-only covariates plus the same finite support flags, with fixed scales."""
    inv = packet["inverse"]
    users, ports = map(int, packet["dims"])
    src = np.stack([s["tx_port_positions"] for s in states])
    angles = np.stack([s["tx_port_orientations_rad"] for s in states])
    rx = np.asarray(states[0]["rx_port_positions"])
    actor = states[0]["actors"][0]
    r = np.asarray(actor["rotation_matrix"])
    origin = np.asarray(actor["position_m"])
    source = np.zeros((ports, 3))
    look = np.zeros_like(source)
    source[inv] = ((src - origin) @ r) / 30
    look[inv] = (
        np.stack(
            (
                np.cos(angles[..., 0]) * np.cos(angles[..., 1]),
                np.sin(angles[..., 0]) * np.cos(angles[..., 1]),
                -np.sin(angles[..., 1]),
            ),
            axis=-1,
        )
        @ r
    )
    shape = (users, ports, 3)
    count = np.zeros((users, ports))
    los = np.zeros_like(count)
    count[:, inv] = counts.transpose(1, 0, 2)
    los[:, inv] = direct.transpose(1, 0, 2)
    velocity = np.asarray(actor["velocity_m_s"]) @ r / 20
    pieces = [
        np.broadcast_to(source[None], shape),
        np.broadcast_to(((rx - origin) @ r / 30)[:, None], shape),
        np.broadcast_to(look[None], shape),
        np.broadcast_to(velocity, shape),
        np.log1p(count)[..., None],
        los[..., None],
    ]
    return np.concatenate(pieces, axis=-1).astype(np.float32)


def match_support(packet, certified, arm):
    geometries = defaultdict(list)
    physical = packet["inverse"][arm]
    _, ports = packet["dims"]
    for order in range(1, 4):
        prefix = f"o{order}_"
        if prefix + "actor" not in packet:
            continue
        mask = packet[prefix + "actor"]
        for link, vertices in zip(
            packet[prefix + "link"][mask],
            packet[prefix + "vertices"][mask],
            strict=True,
        ):
            u, pos = divmod(int(link), int(ports))
            for j in np.flatnonzero(physical == pos):
                geometries[u, j, order].append(vertices)
    total = hit = 0
    for ((u, _, j), word), rows in certified.items():
        total += 1
        predicted = geometries[u, j, len(word)]
        if predicted:
            delta = (
                np.asarray(predicted)[:, None] - np.asarray([r[0] for r in rows])[None]
            )
            hit += int((np.linalg.norm(delta, axis=-1).max(axis=-1) <= 0.002).any())
    return [hit, total]


def prepare(root, out, split, first_hit, frozen):
    data, folds = inventory(root)
    if split == "test":
        if frozen is None:
            raise ValueError("A frozen fit is required before reading the test payload")
        model = json.loads(frozen.read_text())
        if (
            model["status"] != "frozen"
            or model["data_plan_sha256"] != data["plan_sha256"]
            or model["selection_folds"] != ["train", "validation"]
        ):
            raise ValueError("Fit does not isolate the frozen test set")
    archive, digest, frames = folds[split]
    if sha_file(archive) != digest:
        raise ValueError("Merged fold changed")
    evidence = labels(root, split, digest, frames)
    target = out / "pack" / split
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = target / "manifest.json"
    frozen_hash = sha_file(frozen) if split == "test" else None
    if manifest_path.is_file():
        prior_manifest = json.loads(manifest_path.read_text())
        if (
            prior_manifest["archive_sha256"] != digest
            or prior_manifest["frozen_fit_sha256"] != frozen_hash
            or prior_manifest["first_hit_sha256"] != sha_file(first_hit)
        ):
            raise ValueError("This pack is already bound to a different study")
    outputs = {}
    static_cache = None
    mesh = None
    previous = None
    with h5py.File(archive, "r") as h:
        for row in frames:
            name = row["id"]
            dest = target / f"{name}.npz"
            if previous != row["route_id"]:
                static_cache = None
                previous = row["route_id"]
            if dest.exists():
                with np.load(dest, allow_pickle=False) as prior:
                    if (
                        str(prior["schema"]) != PACK_SCHEMA
                        or str(prior["fold_sha256"]) != digest
                    ):
                        raise ValueError(f"Stale pack {dest}")
                outputs[name] = sha_file(dest)
                continue
            started = perf_counter()
            g = h[name]
            cfg = json.loads(g.attrs["config"])
            states = [
                json.loads(g[arm]["physical_json"].asstr()[()]) for arm in MEMBERS
            ]
            if mesh is None:
                mesh = Mesh(cfg, FirstHit(first_hit), "full64")
                locator = LocalModes(mesh)
                static_locator = LocalModes(mesh, actor_probes=False, compose=False)
            # Solver inputs above are current physical states only. Read H/CIR below,
            # after the physical packet and comparator have been fixed.
            packet, trace = prepare_actions(mesh, cfg, states, locator)
            if static_cache is None:
                static_packet, _ = prepare_actions(
                    mesh, cfg, [dict(x, actors=[]) for x in states], static_locator
                )
                static_cache = (exact(static_packet, (0, 1, 2, 3)), states)
            static_h, static_states = static_cache
            for a, b in zip(states, static_states, strict=True):
                for k in (
                    "tx_port_positions",
                    "tx_port_orientations_rad",
                    "rx_port_positions",
                    "rx_port_orientations_rad",
                ):
                    np.testing.assert_array_equal(a[k], b[k])
            actor_packet = subset_actor(packet)
            count, direct = support_maps(packet)
            rows = [
                read_native(g[arm], cfg, evidence.get((name, arm))) for arm in MEMBERS
            ]
            native, native_actor, native_los, support_target, support_known = (
                np.stack([r[k] for r in rows]) for k in range(5)
            )
            matches = np.asarray(
                [match_support(packet, r[5], arm) for arm, r in enumerate(rows)]
            )
            model_input = data_features(packet, states, count, direct)
            current_actor = states[0]["actors"][0]
            temporary = dest.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(
                    stream,
                    **actor_packet,
                    schema=PACK_SCHEMA,
                    route_id=row["route_id"],
                    frame=int(row["step"]),
                    event=row["event"],
                    witness=(row["los_probe"]["rx"], row["los_probe"]["tx"]),
                    fold_sha256=digest,
                    target=native,
                    target_actor=native_actor,
                    target_los=native_los,
                    support_target=support_target,
                    support_known=support_known,
                    support_matches=matches,
                    support_count=count,
                    input_los=direct,
                    data_features=model_input,
                    geometry_s=trace["geometry_s"],
                    physics=exact(packet, (0, 1, 2, 3)),
                    static=static_h,
                    actor_physics=exact(actor_packet, (1, 2, 3)),
                    low=exact(packet, (0, 1)),
                    actor_low=exact(actor_packet, (1,)),
                    rotation=current_actor["rotation_matrix"],
                    velocity=current_actor["velocity_m_s"],
                )
            temporary.rename(dest)
            outputs[name] = sha_file(dest)
            print(
                f"{split}/{name} {perf_counter() - started:.2f}s support {matches.sum(axis=0).tolist()}",
                flush=True,
            )
    write_json(
        manifest_path,
        dict(
            split=split,
            archive_sha256=digest,
            plan_sha256=data["plan_sha256"],
            frozen_fit_sha256=frozen_hash,
            paths=outputs,
            first_hit_sha256=sha_file(first_hit),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("audit", "pack"))
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT_ROOT / "results/geometry")
    p.add_argument("--split", choices=FOLDS)
    p.add_argument("--first-hit", type=Path, default=DEFAULT_HIT)
    p.add_argument("--frozen", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.step == "audit":
        audit(a.root, a.out)
    elif a.split is None or not (a.out / "audit.json").is_file():
        p.error("Provide the named fold and audit the corpus before packing")
    else:
        prepare(a.root, a.out, a.split, a.first_hit, a.frozen)


if __name__ == "__main__":
    main()
