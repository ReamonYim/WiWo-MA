"""Partition reflected-field errors without merging or changing native records."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

import h5py
import numpy as np

from nwt_accel_pipeline import atomic_json
from nwt_accel_physics import aggregate as accumulate
from nwt_group_store import table_dict
from nwt_native_support import ACTOR_PREFIX
from nwt_production import RUN_ROOT
from nwt_reference_convergence import load_solve
from pnwo_evaluate import aggregate, energy_ratio, score
from pnwo_v2_geometry import physical


def model_order(packet, action, order, selected=None):
    key = f"o{order}_"
    fields = {k: packet[k] for k in ("dims", "carrier", "offsets")}
    fields["inverse"] = packet["inverse"][action : action + 1]
    fields.update(
        {
            k: v if selected is None else v[selected]
            for k, v in packet.items()
            if k.startswith(key)
        }
    )
    return physical(fields)[f"o{order}"][0, :, None]


def partition(packet, action, tables, native):
    ntx = native.shape[2]
    mapping = packet["inverse"][action]
    inv_map = {int(i): port for port, i in enumerate(mapping)}
    total = np.zeros_like(native, dtype=complex)
    result = {}
    for order in range(4):
        key = f"o{order}_"
        link = packet.get(key + "link", np.empty(0, int))
        lookup = defaultdict(list)
        for i, k in enumerate(link.tolist()):
            lookup[k].append(i)
        got = np.zeros_like(native, dtype=complex)
        missed = np.zeros_like(got)
        selected = np.zeros(len(link), bool)
        aliases = np.zeros(len(link), int)
        label_by_mode = np.zeros((len(link), len(packet["offsets"])), complex)
        identities = defaultdict(set)
        observed_coefficients = {}
        distinct_electromagnetic_records = set()
        for tab in tables:
            ids = np.flatnonzero(
                np.count_nonzero(tab["interaction_types"], axis=1) == order
            )
            if not len(ids):
                continue
            names = json.loads(str(tab["object_map_json"]))
            car = np.isin(
                tab["object_ids"][ids, :order],
                [int(k) for k, v in names.items() if v.startswith(ACTOR_PREFIX)],
            )
            values = tab["coefficient"][ids].astype(complex)[:, None] * np.exp(
                -2j * np.pi * tab["delay_s"][ids, None] * packet["offsets"]
            )
            found = np.zeros(len(ids), bool)
            assignments = np.full(len(ids), -1, dtype=int)
            for j, (user, port) in enumerate(
                zip(tab["user"][ids], tab["tx_port"][ids], strict=True)
            ):
                candidates = lookup.get(int(user * packet["dims"][1] + mapping[port]))
                if not candidates:
                    continue
                indices = np.array(candidates)
                if order:
                    d = np.linalg.norm(
                        packet[key + "vertices"][indices]
                        - tab["vertices"][ids[j], :order],
                        axis=-1,
                    ).max(1)
                    same = (packet[key + "actor_bounces"][indices] == car[j]).all(1)
                    d[~same] = np.inf
                    index = d.argmin()
                    if d[index] > 0.002:
                        continue
                    matched = indices[index]
                else:
                    matched = indices[0]
                found[j] = True
                assignments[j] = matched
                selected[matched] = True
                aliases[matched] += 1
                raw = ids[j]
                identities[matched].add(
                    tuple(
                        (names[str(int(obj))], int(primitive), int(kind))
                        for obj, primitive, kind in zip(
                            tab["object_ids"][raw, :order],
                            tab["primitive_ids"][raw, :order],
                            tab["interaction_types"][raw, :order],
                            strict=True,
                        )
                    )
                )
                coefficient = complex(tab["coefficient"][raw])
                delay = float(tab["delay_s"][raw])
                earlier = observed_coefficients.setdefault(
                    matched, (coefficient, delay)
                )
                if (
                    abs(coefficient - earlier[0])
                    > 1e-5 * max(abs(coefficient), abs(earlier[0]), 1e-30)
                    or abs(delay - earlier[1]) > 1e-12
                ):
                    distinct_electromagnetic_records.add(matched)
            np.add.at(label_by_mode, assignments[found], values[found])
            flat = tab["user"][ids] * ntx + tab["tx_port"][ids]
            got += accumulate(values[found], flat[found], native.shape)
            missed += accumulate(values[~found], flat[~found], native.shape)
        total += got + missed
        part = model_order(packet, action, order, selected)
        all_geo = model_order(packet, action, order)
        terms = {
            "matched_field_delta": part - got,
            "unmatched_native": -missed,
            "unmatched_geometry": all_geo - part,
        }
        energy = {k: energy_ratio(x, native) for k, x in terms.items()}
        error = energy_ratio(all_geo - got - missed, native)
        np.testing.assert_allclose(
            sum(terms.values()), all_geo - got - missed, atol=1e-14, rtol=0.0
        )
        active = np.isin(np.mod(link, packet["dims"][1]), list(inv_map))
        multiple = aliases > 1
        repeated_rows = link[multiple]
        repeat_links = (repeated_rows // packet["dims"][1]) * ntx + np.array(
            [inv_map[int(x % packet["dims"][1])] for x in repeated_rows], dtype=int
        )
        repeated_native = accumulate(
            label_by_mode[multiple], repeat_links, native.shape
        )
        repeated_model = model_order(packet, action, order, multiple)
        multiplicity_error = repeated_model - repeated_native
        singleton_error = part - got - multiplicity_error
        alias_power = energy_ratio(multiplicity_error, native)
        singleton_power = energy_ratio(singleton_error, native)
        result[str(order)] = dict(
            native_matched_energy=energy_ratio(got, native),
            model_matched_energy=energy_ratio(part, native),
            error_by_term=energy,
            coherent_error_energy=error,
            signed_cross_energy=error - sum(energy.values()),
            geometry_records=int(active.sum()),
            matched_geometry_records=int(selected.sum()),
            native_records_matched=int(aliases.sum()),
            multiple_native_rows_per_geometry_mode=int((aliases > 1).sum()),
            max_native_rows_on_one_geometry_mode=int(aliases.max(initial=0)),
            matched_field_partition=dict(
                singleton_error_energy=singleton_power,
                multiple_record_error_energy=alias_power,
                signed_cross_energy=energy["matched_field_delta"]
                - alias_power
                - singleton_power,
            ),
            multiple_native_records_same_ordered_primitives=int(
                sum(len(identities[i]) == 1 for i in np.flatnonzero(multiple))
            ),
            multiple_native_records_same_primitives_and_close_cir=int(
                sum(
                    len(identities[i]) == 1
                    and i not in distinct_electromagnetic_records
                    for i in np.flatnonzero(multiple)
                )
            ),
        )
    np.testing.assert_allclose(total, native, rtol=3e-5, atol=2e-10)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=RUN_ROOT)
    a = p.parse_args()
    if a.out.exists():
        p.error("Select an unused output receipt")
    group = "validation-000000"
    with np.load(a.study / "validation" / f"{group}.npz", allow_pickle=False) as f:
        pack = dict(f.items())
    waves = physical(pack)
    full = sum(waves.values())
    select = ["control", "positive", "combined"]
    tags = pack["tags"].tolist()
    index = [tags.index(s) for s in select]
    reference = a.root / "accelerated/physics-study/convergence-l40"
    manifest = json.loads((reference / "run.json").read_text())
    profiles = {}
    frozen = a.root / "merged/full64/validation/native.h5"
    with h5py.File(frozen) as f:
        g = f[group]["control"]
        profiles["frozen_100k"] = dict(
            control=partition(
                pack,
                index[0],
                list(table_dict(v) for v in g["path_tables"].values()),
                g["H"][:],
            )
        )
    for raw in ("seed42_200k", "seed42_500k"):
        book = {}
        chosen = []
        for i, tag in zip(index, select, strict=True):
            rel = Path("full64/validation") / group / raw / tag
            _, correct, tables = load_solve(
                reference / rel, manifest["solves"][rel.as_posix()]
            )
            book[tag] = partition(pack, i, tables, correct)
            chosen.append(correct[:, 0])
        metrics = score(
            select,
            np.stack(chosen),
            {"all": full[index], "order_0_1": (waves["o0"] + waves["o1"])[index]},
            7.32e-15,
        )
        profiles[raw] = dict(states=book, comparison=aggregate({group: metrics}))
    atomic_json(
        a.out,
        dict(
            scope="Comparison of finite-mode geometry and archived raw native path ensembles. No deduplication of native rows.",
            profiles=profiles,
        ),
    )


if __name__ == "__main__":
    main()
