"""Independently resolve archived propagation identities and their coherent errors."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json
from nwt_native_support import ACTOR_PREFIX, SpecularFaces
from nwt_production import BASE, RUN_ROOT
from nwt_reference_convergence import load_solve
from pnwo_certified_field import compare_geometry, field_breakdown
from pnwo_high_order import FirstHit, Mesh, compile_first_hit
from pnwo_reference import attribution_metrics, compare_attribution
from pnwo_v2_geometry import angular_operands, stationary
from wiwo_ma.neural_sim.wave import rotations, unit, propagation
from wiwo_ma.platform.config import frequency_offsets

C = 299792458.0
GROUP = "validation-000000"
TAGS = ("control", "positive", "combined")


def keyed_rows(tables):
    rows = defaultdict(list)
    for tab in tables:
        names = json.loads(str(tab["object_map_json"]))
        for i, order in enumerate(np.count_nonzero(tab["interaction_types"], axis=1)):
            link = (
                int(tab["user"][i]),
                int(tab["rx_element"][i]),
                int(tab["tx_port"][i]),
            )
            surfaces = tuple(
                zip(
                    (names[str(int(j))] for j in tab["object_ids"][i, :order]),
                    map(int, tab["primitive_ids"][i, :order]),
                    map(int, tab["interaction_types"][i, :order]),
                    strict=True,
                )
            )
            rows[link, surfaces].append(
                (
                    tab["vertices"][i, :order].astype(float),
                    float(tab["delay_s"][i]),
                    complex(tab["coefficient"][i]),
                    tab["source_positions"][i],
                    tab["target_positions"][i],
                )
            )
    return rows


def field(coeff, delay, offsets):
    return coeff * np.exp(-2j * np.pi * delay * offsets)


def reconstruct(keys, state, cfg, catalog, mesh, offsets):
    posed = catalog.pose(state)
    tx = np.asarray(state["tx_port_positions"], float)
    rx = np.asarray(state["rx_port_positions"], float)
    tx_r = rotations(np.asarray(state["tx_port_orientations_rad"]))
    rx_r = rotations(np.asarray(state["rx_port_orientations_rad"]))
    radio = cfg["radio"]
    carrier = radio["carrier_hz"]
    out = {}
    for order in range(4):
        selected = [k for k in keys if len(k[1]) == order]
        if not selected:
            continue
        users = np.array([v[0][0] for v in selected])
        ports = np.array([v[0][2] for v in selected])
        triangles = np.empty((len(users), order, 3, 3))
        laws = np.empty((len(users), order, 4))
        if order:
            for j in range(order):
                by_object = defaultdict(list)
                for i, k in enumerate(selected):
                    name, primitive, interaction = k[1][j]
                    if interaction != 1:
                        raise ValueError(
                            "Only specular reflection belongs in this archived experiment"
                        )
                    by_object[name].append((i, primitive))
                for name, entries in by_object.items():
                    idx, primitive_ids = np.asarray(entries).T
                    triangles[idx, j], material = catalog.triangles(
                        name, primitive_ids, posed
                    )
                    laws[idx, j] = material[0]
            normals = unit(
                np.cross(
                    triangles[:, :, 1] - triangles[:, :, 0],
                    triangles[:, :, 2] - triangles[:, :, 0],
                )
            )
            raw, finite = stationary(tx[ports], rx[users], triangles, normals)
        else:
            normals = np.empty((len(users), 0, 3))
            raw = np.stack((tx[ports], rx[users]), axis=1)
            finite = np.ones(len(users), bool)
        actor = state["actors"][0]
        visible = np.zeros_like(finite)
        eligible = np.flatnonzero(finite)
        for j in range(order + 1):
            eligible = eligible[
                mesh.clear(raw[eligible, j], raw[eligible, j + 1], actor)
            ]
        visible[eligible] = True
        if not len(eligible):
            continue
        chain = raw[eligible]
        face_normals = normals[eligible]
        directions = unit(np.diff(chain, axis=1))
        angle = np.abs(np.sum(directions[:, :-1] * face_normals, axis=-1))
        reflected = (
            directions[:, :-1]
            - 2
            * np.sum(directions[:, :-1] * face_normals, axis=-1)[..., None]
            * face_normals
        )
        violation = np.linalg.norm(directions[:, 1:] - reflected, axis=-1)
        operand = angular_operands(
            chain,
            face_normals,
            laws[eligible],
            tx_r[ports[eligible]],
            rx_r[users[eligible]],
            cfg,
        )
        if order:
            e = operand["source"]
            for j in range(order):
                if j:
                    e = (operand["transport"][:, j - 1] @ e[..., None])[..., 0]
                e = e * operand["reflection"][:, j]
            value = np.sum(operand["receiver"] * e, axis=-1)
        else:
            value = operand["direct"]
        c0 = value * propagation(operand["length"], carrier, np.zeros(1))[:, 0]
        for j, i in enumerate(eligible):
            out[selected[i]] = dict(
                positions=chain[j],
                faces=triangles[i],
                materials=laws[i],
                normal=face_normals[j],
                coeff=c0[j],
                length=operand["length"][j],
                directions=directions[j],
                incidence=angle[j],
                law_max=float(violation[j].max(initial=0.0)),
                jones=operand["reflection"][j] if order else np.empty((0, 2), complex),
            )
    return out


def complex_pair(x):
    return [float(x.real), float(x.imag)]


def audit(native, records, resolved, offsets):
    terms = {
        k: np.zeros_like(native, dtype=complex)
        for k in (
            "missing_or_failed_finite_visibility",
            "single_record_field_difference",
            "multiple_record_first_vs_physics",
            "multiple_record_extra_field",
            "mixed_actor_residual",
        )
    }
    native_rebuilt = np.zeros_like(native, dtype=complex)
    predicted = np.zeros_like(native, dtype=complex)
    stats = Counter()
    graph = defaultdict(Counter)
    ranked = []
    for key, rows in records.items():
        link, surfaces = key
        order = len(surfaces)
        bucket = graph[str(order)]
        bucket["identities"] += 1
        bucket["records"] += len(rows)
        exact_set = {
            row[0].tobytes()
            + np.float64(row[1]).tobytes()
            + np.complex128(row[2]).tobytes()
            for row in rows
        }
        n_fields = [field(row[2], row[1], offsets) for row in rows]
        total = sum(n_fields)
        native_rebuilt[link] += total
        if len(rows) > 1:
            bucket["repeated_identities"] += 1
            bucket["additional_byte_identical_records"] += len(rows) - len(exact_set)
        if key not in resolved:
            terms["missing_or_failed_finite_visibility"][link] -= total
            bucket["failed_finite_or_visibility"] += 1
            continue
        reference = resolved[key]
        reference_field = field(reference["coeff"], reference["length"] / C, offsets)
        predicted[link] += reference_field
        if len(rows) > 1:
            bucket["repeated_with_one_finite_visible_solution"] += 1
            first = n_fields[0]
            if any(name.startswith(ACTOR_PREFIX) for name, _, _ in surfaces):
                terms["mixed_actor_residual"][link] += reference_field - total
            else:
                terms["multiple_record_first_vs_physics"][link] += (
                    reference_field - first
                )
                terms["multiple_record_extra_field"][link] -= sum(n_fields[1:])
            if len(exact_set) == 1:
                stats["repeated_with_all_fields_bit_identical"] += 1
            ranked.append(
                (
                    float(
                        np.vdot(reference_field - total, reference_field - total).real
                    ),
                    key,
                )
            )
        elif any(name.startswith(ACTOR_PREFIX) for name, _, _ in surfaces):
            terms["mixed_actor_residual"][link] += reference_field - total
        else:
            terms["single_record_field_difference"][link] += reference_field - total
    np.testing.assert_allclose(native_rebuilt, native, rtol=3e-5, atol=2e-10)
    error = predicted - native_rebuilt
    np.testing.assert_allclose(sum(terms.values()), error, rtol=1e-11, atol=2e-15)
    norm = max(float(np.vdot(native_rebuilt, native_rebuilt).real), 1e-30)
    keys = list(terms)
    cross = {
        f"{a} × {b}": 2 * float(np.vdot(terms[a], terms[b]).real) / norm
        for i, a in enumerate(keys)
        for b in keys[i + 1 :]
    }
    top = []
    for energy, key in sorted(ranked, reverse=True)[:24]:
        link, surfaces = key
        row = resolved[key]
        details = []
        for pt, delay, coeff, source, target in records[key]:
            source_vertex = np.concatenate((source[None], pt, target[None]))
            path_legs = np.diff(source_vertex, axis=0)
            received_dir = unit(path_legs)
            residual = np.max(np.linalg.norm(received_dir - row["directions"], axis=-1))
            details.append(
                dict(
                    vertices_m=pt.tolist(),
                    length_m=float(np.linalg.norm(path_legs, axis=-1).sum()),
                    unit_leg_directions=received_dir.tolist(),
                    direction_chord_error=float(residual),
                    delay_s=delay,
                    delay_residual_s=float(delay - row["length"] / C),
                    coefficient=complex_pair(coeff),
                    amplitude_ratio=float(abs(coeff) / max(abs(row["coeff"]), 1e-30)),
                    phase_error_rad=float(np.angle(coeff * row["coeff"].conjugate())),
                    max_vertex_shift_m=float(
                        np.linalg.norm(pt - row["positions"][1:-1], axis=-1).max(
                            initial=0.0
                        )
                    ),
                )
            )
        top.append(
            dict(
                link=link,
                ordered_object_primitive_type=surfaces,
                residual_energy_over_total=energy / norm,
                solved_hit_points=row["positions"].tolist(),
                material_parameters=row["materials"].tolist(),
                triangle_vertices=row["faces"].tolist(),
                normal_vectors=row["normal"].tolist(),
                incidence_cosines=row["incidence"].tolist(),
                reflection_law_max_direction_error=row["law_max"],
                jones_diagonal=[[complex_pair(v) for v in a] for a in row["jones"]],
                geometric_delay_s=float(row["length"] / C),
                projected_coefficient=complex_pair(row["coeff"]),
                records=details,
            )
        )
    return dict(
        order_counts=graph,
        exact_records=stats,
        coherent=attribution_metrics(terms, error, native_rebuilt),
        pairwise_signed_cross_terms=cross,
        top_independently_resolved_modes=top,
    ), terms


def budget_rows(tables):
    counts = Counter(int(j) for t in tables for j in t["tx_port"])
    return max(counts.values(), default=0)


def colocated_facets(records, resolved):
    """Separate physical path differences from vertex-only matching ambiguities."""
    grouped = defaultdict(list)
    for key in records.keys() & resolved.keys():
        if key[1]:
            grouped[key[0], len(key[1])].append(resolved[key])
    counts = Counter()
    for rows in grouped.values():
        for i, a in enumerate(rows):
            for b in rows[:i]:
                distance = np.linalg.norm(
                    a["positions"][1:-1] - b["positions"][1:-1], axis=1
                ).max()
                if distance > 0.002:
                    counts["separated_finite_trajectory_pairs"] += 1
                    continue
                assert distance >= 0
                cosine = np.abs(np.einsum("ij,ij->i", a["normal"], b["normal"]))
                if (cosine < 1 - 5e-9).any() or not np.array_equal(
                    a["materials"], b["materials"]
                ):
                    counts["close_but_different_planes_or_material"] += 1
                else:
                    counts["close_coplanar_equal_material_distinct_raw_ids"] += 1
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=RUN_ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-packet", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    archive = a.root / "accelerated/physics-study/convergence-l40"
    report = json.loads((archive / "run.json").read_text())
    folder = Path("full64/validation") / GROUP
    profiles = [
        "nominal",
        "repeat",
        "seed43_100k",
        "seed42_200k",
        "seed43_200k",
        "seed42_500k",
        "seed43_500k",
    ]
    extended = a.root / "accelerated/physics-study/pnwo/reference-l40-1m2m"
    more = None
    if (extended / "run.json").is_file():
        more = json.loads((extended / "run.json").read_text())
    library = a.out / "first-hit.so"
    compile_first_hit(library)
    fitted = None
    if a.model_packet:
        with np.load(a.model_packet, allow_pickle=False) as z:
            fitted = dict(z.items())
    modeled = {}
    collected = {}
    comparison = {}
    begin = perf_counter()
    for tag in TAGS:
        state = json.loads(
            (archive / folder / f"{tag}-frozen-physical.json").read_text()
        )
        samples = {}
        runs = [(name, archive, report) for name in profiles]
        if more:
            runs += [(x["name"], extended, more) for x in more["profiles"]]
        for name, original, receipt in runs:
            key = folder / name / tag
            proof = receipt["solves"].get(key.as_posix())
            if not proof:
                continue
            cfg, h, tables = load_solve(original / key, proof)
            samples[name] = (cfg, h, keyed_rows(tables), budget_rows(tables))
        cfg = next(iter(samples.values()))[0]
        offsets = frequency_offsets(cfg)
        if tag == "control":
            mesh = Mesh(cfg, FirstHit(library), "full64")
            catalog = SpecularFaces(cfg, BASE / "town-assets")
        union = set().union(*(x[2].keys() for x in samples.values()))
        solved = reconstruct(sorted(union), state, cfg, catalog, mesh, offsets)
        for name, (configuration, h, rows, observed) in samples.items():
            value, terms = audit(h, rows, solved, offsets)
            value.update(
                compacted_records_per_tx_max=observed,
                configured_path_cap=configuration["rt"]["max_num_paths_per_src"],
                diffuse_reflection=configuration["rt"]["diffuse_reflection"],
                colocated_facets=colocated_facets(rows, solved),
            )
            if fitted is not None and name in ("nominal", "seed42_200k", "seed42_500k"):
                np.testing.assert_array_equal(fitted["offsets"], offsets)
                index = fitted["tags"].tolist().index(tag)
                value["physical_certified_comparison"], parts = compare_geometry(
                    fitted, index, h, rows, solved
                )
                modeled.setdefault(name, {})[tag] = parts
            collected.setdefault(name, {})[tag] = value
            comparison.setdefault(name, {})[tag] = (
                h,
                terms,
                Counter({k: len(v) for k, v in rows.items()}),
                {
                    (*key[0], key[1]): [(v[0], v[2], v[1]) for v in vs]
                    for key, vs in rows.items()
                },
            )
        print("Identity audit", tag, len(union), len(solved), flush=True)
    shifts = {}
    for name, states in comparison.items():
        if name == "nominal":
            continue
        old, new = comparison["nominal"], states
        left, right = old["control"][2], new["control"][2]
        common = left.keys() & right.keys()
        shifts[name] = dict(
            shared_control_identities=len(common),
            shared_control_identities_changed_multiplicity=sum(
                left[k] != right[k] for k in common
            ),
            disappeared_control_identities=len(left.keys() - right.keys()),
            new_control_identities=len(right.keys() - left.keys()),
            delta={},
        )
        if "seed42" in name and set(states) == set(TAGS):
            shifts[name]["native_cross_budget_coherent_terms"] = compare_attribution(
                {tag: (row[0], row[3]) for tag, row in old.items()},
                {tag: (row[0], row[3]) for tag, row in new.items()},
                offsets,
            )
        for tag in ("positive", "combined"):
            if tag not in states:
                continue
            h, terms, _, _ = states[tag]
            h0, t0, _, _ = states["control"]
            delta = h.astype(complex) - h0
            error = {k: terms[k] - t0[k] for k in terms}
            shifts[name]["delta"][tag] = attribution_metrics(
                error, sum(error.values()), delta
            )
    pairwise = {}
    for name, families in modeled.items():
        pairwise[name] = {}
        for tag in ("positive", "combined"):
            d = {k: v - families["control"][k] for k, v in families[tag].items()}
            y = (
                comparison[name][tag][0].astype(complex)
                - comparison[name]["control"][0]
            )
            pairwise[name][tag] = field_breakdown(d, y, sum(d.values()))
    atomic_json(
        a.out / "result.json",
        dict(
            scope="Full native Jones-projected V/V CIR; ordered object/primitive identity plus exact finite visible mirror solution.",
            physical_supports_are_diagnostic=True,
            new_cuda_executed=False,
            time_s=perf_counter() - begin,
            complete_reference_extension=bool(more and more["status"] == "completed"),
            profiles=collected,
            budget_comparisons=shifts,
            paired_certified_geometry=pairwise,
        ),
    )


if __name__ == "__main__":
    main()
