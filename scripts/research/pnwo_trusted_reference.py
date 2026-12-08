"""Build support-conditioned physical certificates beside immutable native CIR."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

import nwt_reference_convergence as native
from nwt_accel_pipeline import atomic_json, digest
from nwt_native_results import load_json
from nwt_native_support import SpecularFaces
from nwt_production import BASE
from nwt_reference_isolated import verify_commits
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import C, field, keyed_rows, reconstruct
from pnwo_reference import attribution_metrics
from wiwo_ma.platform.config import frequency_offsets
from wiwo_ma.platform.storage import plain


def certifies(key, row, proof, tx, rx):
    user, _, port = key[0]
    vertices, delay, coefficient, source, target = row
    if (
        proof is None
        or not np.array_equal(source, tx[port])
        or not np.array_equal(target, rx[user])
    ):
        return False
    hits = proof["positions"][1:-1]
    scale = max(abs(proof["coeff"]), 1e-12)
    return (
        proof["law_max"] <= 1e-8
        and np.linalg.norm(hits - vertices, axis=-1).max(initial=0) <= 0.002
        and abs(proof["length"] / C - delay) <= 2e-12
        and abs(proof["coeff"] - coefficient) <= 0.035 * scale + 2e-10
    )


def decomposition(left, right, lcert, rcert, offsets, shape):
    rows = Counter()
    terms = defaultdict(lambda: np.zeros(shape, complex))
    record_groups = {}
    for key in left.keys() | right.keys():
        a, b = left.get(key, []), right.get(key, [])
        xa, xb = lcert.get(key, ()), rcert.get(key, ())
        # Match the original slots geometrically, retaining all unmatched slots.
        aa, bb = ([(x[0], x[2], x[1]) for x in group] for group in (a, b))
        ma, mb = {}, {}
        if a and b:
            for _, x, y, _, ambiguous in native.min_vertex_pairs(
                {(*key[0], key[1]): aa}, {(*key[0], key[1]): bb}
            ):
                ma[id(x)] = (id(y), ambiguous)
                mb[id(y)] = id(x)
        these = defaultdict(lambda: np.zeros(len(offsets), complex))
        for side, group, flags, seen, sign in (
            ("lost_identity", aa, xa, ma, -1),
            ("new_identity", bb, xb, mb, +1),
        ):
            for i, row in enumerate(group):
                if id(row) in seen:
                    name = "matched_field_shift"
                elif a and b:
                    name = "same_identity_extra_slots"
                else:
                    name = side
                status = "finite_record_supported" if flags[i] else "unresolved"
                term = f"{name}/{status}"
                value = sign * field(row[1], row[2], offsets)
                terms[term][key[0]] += value
                these[term] += value
                rows[term] += 1
        mixed = sum(these.values())
        energy = float(np.vdot(mixed, mixed).real)
        record_groups[key] = (energy, len(a), len(b), int(sum(xa)), int(sum(xb)))
        if a and b and len(a) != len(b):
            rows["same_identity_changed_count"] += 1
        rows["ambiguous_slot_assignments"] += sum(int(item[1]) for item in ma.values())
    return terms, rows, record_groups


def summary(terms, diff, reference):
    norm = max(float(np.vdot(reference, reference).real), 1e-30)
    structural = {}
    for category in (
        "matched_field_shift",
        "new_identity",
        "lost_identity",
        "same_identity_extra_slots",
    ):
        structural[category] = sum(
            v for k, v in terms.items() if k.startswith(category)
        )
        structural[category] = np.broadcast_to(structural[category], diff.shape)
    return dict(
        **attribution_metrics(terms, diff, reference),
        structural=attribution_metrics(structural, diff, reference),
        pairwise_coherent_cross_terms={
            f"{a} × {b}": 2 * float(np.vdot(x, y).real) / norm
            for (a, x), (b, y) in combinations(structural.items(), 2)
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--extension", type=Path, required=True)
    cli.add_argument("--first-hit", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli_args = cli.parse_args()
    a = cli_args
    a.out.mkdir(parents=True, exist_ok=False)
    report = load_json(a.extension / "run.json")
    old = load_json(a.archive / "run.json")
    groups = list(native.frozen_groups(report["groups"]))
    verify_commits(a.extension, report, groups)
    if report["status"] != "completed" or len(report["solves"]) != 24:
        raise ValueError("Require the completed 24-state campaign")
    cfg = groups[0].config
    mesh = Mesh(cfg, FirstHit(a.first_hit), "full64")
    catalog = SpecularFaces(cfg, BASE / "town-assets")
    result = {}
    for group in groups:
        prefix = Path(*group.selector.split(":"))
        group_report = result.setdefault(group.selector, {})
        held = {}
        for tag in native.TAGS:
            state = group.frames[tag].physical
            tx, rx = (
                np.array(state["tx_port_positions"]),
                np.array(state["rx_port_positions"]),
            )
            raw, inputs = {}, {}
            for profile in (
                "seed42_500k",
                "seed43_500k",
                *[p["name"] for p in report["profiles"]],
            ):
                parent, manifest = (
                    (a.archive, old)
                    if profile.endswith("500k")
                    else (a.extension, report)
                )
                path = prefix / profile / tag
                cfg, h, tables = native.load_solve(
                    parent / path, manifest["solves"][path.as_posix()]
                )
                raw[profile] = keyed_rows(tables)
                inputs[profile] = h.astype(complex)
            offsets = frequency_offsets(cfg)
            solved = reconstruct(
                sorted(set().union(*raw.values())), state, cfg, catalog, mesh, offsets
            )
            verified = {
                p: {
                    k: [certifies(k, x, solved.get(k), tx, rx) for x in v]
                    for k, v in rows.items()
                }
                for p, rows in raw.items()
            }
            consistent = set.intersection(
                *(
                    set(k for k, v in group.items() if any(v))
                    for group in verified.values()
                )
            )
            common = np.zeros_like(next(iter(inputs.values())))
            for key in sorted(consistent):
                proof = solved[key]
                common[key[0]] += field(proof["coeff"], proof["length"] / C, offsets)
            # This explicitly partial field carries its own support and provenance.
            ids = sorted(consistent)
            np.savez_compressed(
                a.out / f"{prefix.name}-{tag}-certificate.npz",
                H_partial=common,
                frequency_offsets_hz=offsets,
                link=np.array([k[0] for k in ids]),
                interaction_word=np.array([str(k[1]) for k in ids]),
                coefficient=np.array([solved[k]["coeff"] for k in ids]),
                delay_s=np.array([solved[k]["length"] / C for k in ids]),
            )
            l, r = "seed42_2000000rays", "seed42_1000000rays"
            t, counts, impacts = decomposition(
                raw[l], raw[r], verified[l], verified[r], offsets, common.shape
            )
            ref, cur = inputs[l], inputs[r]
            delta = cur - ref
            checked = summary(t, delta, ref)
            if checked["coherent_reconstruction_error_fraction"] > 1e-11:
                raise ValueError("Raw CIR did not close the signed attribution")
            held[tag] = (t, ref, cur)
            denom = float(np.vdot(ref, ref).real)
            group_report[tag] = dict(
                ranks={
                    p: dict(
                        identities=len(v),
                        individually_supported_rows=sum(sum(x) for x in v.values()),
                        original_rows=sum(map(len, v.values())),
                    )
                    for p, v in verified.items()
                },
                strict_common_certified_identities=len(ids),
                strict_common_field_energy_over_native=float(
                    np.vdot(common, common).real
                )
                / denom,
                counts=counts,
                comparison=checked,
                highest_impact=[
                    dict(
                        link=key[0],
                        word=key[1],
                        energy=values[0] / denom,
                        rows_2m=values[1],
                        rows_1m=values[2],
                        supported_2m=values[3],
                        supported_1m=values[4],
                        finite=key in solved,
                        max_law_residual=solved[key]["law_max"]
                        if key in solved
                        else None,
                        independent_field={
                            "vertices_m": solved[key]["positions"],
                            "total_length_m": solved[key]["length"],
                            "delay_s": solved[key]["length"] / C,
                            "projected_coefficient": solved[key]["coeff"],
                            "slab_parameters": solved[key]["materials"],
                            "TE_TM": np.stack(
                                (solved[key]["jones"].real, solved[key]["jones"].imag),
                                axis=-1,
                            ),
                            "incidence_cosines": solved[key]["incidence"],
                        }
                        if key in solved
                        else None,
                    )
                    for key, values in sorted(impacts.items(), key=lambda x: -x[1][0])[
                        :30
                    ]
                ],
            )
            print(prefix.name, tag, len(ids), checked["total_nmse"], flush=True)
        baseline, h0, c0 = held["control"]
        for tag in native.TAGS[1:]:
            parts, h, c = held[tag]
            difference = (c - c0) - (h - h0)
            keys = parts.keys() | baseline.keys()
            group_report[tag]["action_comparison"] = summary(
                {key: parts.get(key, 0) - baseline.get(key, 0) for key in keys},
                difference,
                h - h0,
            )
    atomic_json(
        a.out / "result.json",
        plain(
            dict(
                archive_sha256=digest(a.archive / "run.json"),
                extension_sha256=digest(a.extension / "run.json"),
                gate_scope="Source-conditioned partial certified field. 2M direct four-source comparator unavailable.",
                calibration="Specular V/V finite geometry, material and Jones only. Labels in original archive are immutable.",
                partition_evidence={
                    key: load_json(a.extension / row["path"])
                    for key, row in report["tx_split_validations"].items()
                },
                groups=result,
            )
        ),
    )


if __name__ == "__main__":
    main()
