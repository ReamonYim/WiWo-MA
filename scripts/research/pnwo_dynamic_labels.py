"""Audit moving-Actor event labels without changing or de-duplicating the native CIR."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from nwt_group_store import sha_file, table_dict
from nwt_native_support import ACTOR_PREFIX, SpecularFaces
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, MEMBERS, schedule
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import C, field, keyed_rows, reconstruct
from pnwo_trusted_reference import certifies
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import frequency_offsets

POSITIVE = "certified_observed"
NEGATIVE = "geometry_invalid"
UNKNOWN = "unresolved"


def is_actor(key):
    return any(surface[0].startswith(ACTOR_PREFIX) for surface in key[1])


def interaction_family(key):
    return key[0], tuple((name, interaction) for name, _, interaction in key[1])


def classify(key, rows, proof, tx, rx):
    if proof is None:
        return (UNKNOWN if rows else NEGATIVE), 0
    matching = sum(certifies(key, row, proof, tx, rx) for row in rows)
    if matching:
        return POSITIVE, int(matching)
    return UNKNOWN, 0


def transition(previous, current):
    if previous == NEGATIVE and current == POSITIVE:
        return "certified_birth"
    if previous == POSITIVE and current == NEGATIVE:
        return "certified_death"
    if UNKNOWN in (previous, current):
        return "unresolved"
    return "persistent" if current == POSITIVE else "absent"


def archive_rows(node):
    paths = node["path_tables"]
    return keyed_rows(table_dict(paths[p]) for p in sorted(paths, key=int))


def reduced_fields(rows, cfg, shape):
    """Preserve every emitted complex record in both propagation components."""
    actor = np.zeros(shape, np.complex128)
    los = np.zeros_like(actor)
    counts = Counter()
    offsets = frequency_offsets(cfg)
    for key, group in rows.items():
        if not key[1]:
            dst = los
            name = "los"
        elif is_actor(key):
            dst = actor
            name = (
                "actor_only"
                if all(s[0].startswith(ACTOR_PREFIX) for s in key[1])
                else "actor_static_mixed"
            )
        else:
            counts["static_reflection"] += len(group)
            continue
        counts[name] += len(group)
        for row in group:
            dst[key[0]] += field(row[2], row[1], offsets)
    return actor, los, counts


def energy(value):
    return float(np.vdot(value, value).real)


def audit_route(binding, archive, mesh, catalog):
    cfg = json.loads(archive[binding[0]["id"]].attrs["config"])
    received = {arm: [] for arm in MEMBERS}
    for frame in binding:
        group = archive[frame["id"]]
        if json.loads(group.attrs["config"]) != cfg:
            raise ValueError(
                "Changing endpoint or radio configuration within a trajectory"
            )
        for arm in MEMBERS:
            node = group[arm]
            rows = archive_rows(node)
            state = json.loads(node["physical_json"].asstr()[()])
            h = node["H"][:]
            actor, los, counts = reduced_fields(rows, cfg, h.shape)
            received[arm].append((rows, state, h, actor, los, counts))
    # This union is a diagnostic label ledger per route and arm. The online operator never receives it.
    result = {
        "route_id": binding[0]["route_id"],
        "fold": binding[0]["split"],
        "arms": {},
    }
    for arm, entries in received.items():
        times = []
        union = sorted({key for rows, *_ in entries for key in rows if is_actor(key)})
        previous = {}
        previous_raw = set()
        previous_families = set()
        previous_positions = None
        for frame, (rows, state, h, actor, los, counts) in zip(
            binding, entries, strict=True
        ):
            pos_tx = np.array(state["tx_port_positions"])
            pos_rx = np.array(state["rx_port_positions"])
            # Equivalent settled arms should have fixed endpoints throughout the Actor sequence.
            if previous_positions is not None:
                np.testing.assert_allclose(
                    pos_tx, previous_positions, rtol=0, atol=1e-11
                )
            previous_positions = pos_tx
            probes = frame["los_probe"], frame["reflection_probe"]
            links = [(p["rx"], 0, p["tx"]) for p in probes]
            geometries = reconstruct(
                union, state, cfg, catalog, mesh, frequency_offsets(cfg)
            )
            current = {}
            support = []
            raw = set()
            for key in union:
                original = rows.get(key, ())
                status, n = classify(key, original, geometries.get(key), pos_tx, pos_rx)
                current[key] = status
                if original:
                    raw.add(key)
                support.append(
                    dict(
                        link=key[0],
                        surfaces=key[1],
                        label=status,
                        raw_records=len(original),
                        certified_records=n,
                        transition=transition(previous[key], status)
                        if previous
                        else None,
                    )
                )
            current_families = {
                interaction_family(k)
                for k, status in current.items()
                if status == POSITIVE
            }
            persistent_families = previous_families & current_families
            for key, row in zip(union, support, strict=True):
                row["possible_primitive_handoff"] = (
                    row["transition"] in ("certified_birth", "certified_death")
                    and interaction_family(key) in persistent_families
                )
            probe_link = links[0]
            native_los = bool(rows.get((probe_link, ())))
            # For moved arms query their own endpoint instead of copying the Control witness.
            visible = bool(
                mesh.clear(
                    pos_tx[[probe_link[2]]], pos_rx[[probe_link[0]]], state["actors"][0]
                )[0]
            )
            if arm == "control" and visible == probes[0]["blocked"]:
                raise ValueError(
                    "Geometry-only witness does not replay in the independent mesh"
                )
            h0, a0 = received["control"][frame["step"]][2:4]
            remainder = h.astype(np.complex128) - actor
            times.append(
                dict(
                    id=frame["id"],
                    event=frame["event"],
                    time_s=state["timestamp"],
                    native_LOS=native_los,
                    independent_LOS=visible,
                    native_record_counts=dict(counts),
                    raw_actor_record_births=len(raw - previous_raw)
                    if previous
                    else None,
                    raw_actor_record_deaths=len(previous_raw - raw)
                    if previous
                    else None,
                    label_counts=dict(Counter(current.values())),
                    transition_counts=dict(
                        Counter(
                            r["transition"]
                            for r in support
                            if r["transition"] is not None
                        )
                    ),
                    H_energy=energy(h),
                    possible_primitive_handoffs=sum(
                        r["possible_primitive_handoff"] for r in support
                    ),
                    actor_energy=energy(actor),
                    LOS_energy=energy(los),
                    actor_remainder_cross_term=2
                    * float(np.vdot(actor, remainder).real),
                    action_delta_energy=energy(h - h0),
                    actor_action_delta_energy=energy(actor - a0),
                    reflection_probe_native_records=sum(
                        len(rows[k]) for k in raw if k[0] == links[1]
                    ),
                    support=support,
                )
            )
            previous = current
            previous_raw = raw
            previous_families = current_families
        result["arms"][arm] = times
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--split", choices=("train", "validation", "test"), required=True)
    p.add_argument("--first-hit", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    data = schedule(root / "plan.json")
    merged = root / "merged" / "full64" / a.split
    with (merged / "run.json").open() as f:
        receipt = json.load(f)
    source = merged / "native.h5"
    if (
        receipt["merged_h5_sha256"] != sha_file(source)
        or receipt["plan_sha256"] != data["plan_sha256"]
    ):
        raise ValueError("Dynamic data provenance mismatch")
    bindings = defaultdict(list)
    for task in data["tasks"]:
        row = task["item"]
        if row["split"] == a.split:
            bindings[row["route_id"]].append(row)
    parent = root / "labels" / a.split
    parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha_file(Path(__file__))
    mesh = catalog = None
    with h5py.File(source) as archive:
        for route, rows in bindings.items():
            rows.sort(key=lambda row: row["step"])
            out = parent / f"{route}.json"
            if out.exists():
                with out.open() as f:
                    old = json.load(f)
                if (old["source_sha256"], old["script_sha256"]) != (
                    receipt["merged_h5_sha256"],
                    source_hash,
                ):
                    raise ValueError(
                        "Existing labels belong to another dataset or script version"
                    )
                continue
            if mesh is None:
                cfg = json.loads(archive[rows[0]["id"]].attrs["config"])
                mesh = Mesh(cfg, FirstHit(a.first_hit), "full64")
                catalog = SpecularFaces(cfg, ASSETS)
            started = perf_counter()
            result = audit_route(rows, archive, mesh, catalog)
            write_json(
                out,
                dict(
                    source_sha256=receipt["merged_h5_sha256"],
                    script_sha256=source_hash,
                    label_scope="Observed raw identity and independently reconstructed finite Jones field. "
                    "Missing raw support with valid geometry is unresolved.",
                    **result,
                ),
            )
            print(f"{a.split}/{route}: {perf_counter() - started:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
