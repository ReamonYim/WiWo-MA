"""Factor support, field and phase oracles without modifying native labels."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from nwt_group_store import sha_file, table_dict
from nwt_native_support import SpecularFaces
from pnwo_anchor_kernels import deployed
from pnwo_cir_capture import STUDY as V3
from pnwo_cir_oracle import match, cfr, transport
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, MEMBERS, DynamicScenes
from pnwo_dynamic_dataset import DEFAULT_HIT, inventory
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import keyed_rows, reconstruct
from wiwo_ma.neural_sim.wave import rotations
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import frequency_offsets

STUDY = V3.parent / "dynamic-propagation-support-v4"
C = 299792458.0
FC = 2.8e9


def energy(x):
    return float(np.vdot(x, x).real)


def physical_field(solution, keys, offsets, shape, native_phase=None):
    h = np.zeros(shape, complex)
    for key in sorted(keys):
        if key not in solution:
            continue
        u, _, t = key[0]
        solved = solution[key]
        coef = solved["coeff"]
        if native_phase is not None and key in native_phase:
            z = native_phase[key]
            if abs(z) > 0:
                coef = abs(coef) * z / abs(z)
        h[u, t] += cfr((solved["length"] / C, coef), offsets)
    return h


def coarse(rows):
    grouped = defaultdict(list)
    for (link, surfaces), values in rows.items():
        word = tuple((name, inter) for name, _, inter in surfaces)
        for points, tau, gain, _, dst in values:
            grouped[link, word].append(((tau, gain, points, dst), (link, surfaces)))
    return grouped


def contrast(old, curr, p0, p1, h0, h1, old_physics, new_physics, f):
    shape = h0.shape
    before, after = coarse(old), coarse(curr)
    tx0, tx1 = (np.asarray(x["tx_port_positions"], float) for x in (p0, p1))
    r0, r1 = (rotations(np.asarray(x["tx_port_orientations_rad"])) for x in (p0, p1))
    terms = {
        m: np.zeros(shape, complex)
        for m in (
            "surviving_anchor",
            "retained_deaths",
            "native_births",
            "native_target",
        )
    }
    born_ids = set()
    survived_ids = set()
    target_phase = {}
    phase_error = []
    delay_error = []
    records = defaultdict(int)
    for link, word in before.keys() | after.keys():
        a, b = before.get((link, word), []), after.get((link, word), [])
        pairs, died, born = match([x[0] for x in a], [x[0] for x in b])
        u, _, t = link

        def move(path):
            return transport(path, tx0[t], tx1[t], r0[t], r1[t], f)

        for i, j in pairs:
            terms["surviving_anchor"][u, t] += move(a[i][0])
            survived_ids.add(b[j][1])
        for i in died:
            terms["retained_deaths"][u, t] += move(a[i][0])
        for j in born:
            terms["native_births"][u, t] += cfr(b[j][0], f)
            born_ids.add(b[j][1])
        for ray, key in b:
            terms["native_target"][u, t] += cfr(ray, f)
            target_phase[key] = target_phase.get(key, 0j) + ray[1]
            if key in new_physics and len(curr[key]) == 1:
                z = new_physics[key]
                delay_error.append(abs(z["length"] - ray[0] * C))
                if abs(ray[1]) > 1e-10 and abs(z["coeff"]) > 1e-10:
                    phase_error.append(
                        abs(float(np.angle(z["coeff"] * ray[1].conjugate())))
                    )
        records["matched"] += len(pairs)
        records["born"] += len(born)
        records["died"] += len(died)
    full_anchor = terms["surviving_anchor"] + terms["retained_deaths"]
    # A geometric identity shared by stable and newly discovered rows can be a
    # duplicate SDK contribution. Synthesize every independent finite route once.
    new_unique = born_ids - survived_ids
    birth_physics = physical_field(new_physics, new_unique, f, shape)
    all_phys0 = physical_field(old_physics, old, f, shape)
    all_phys1 = physical_field(new_physics, curr, f, shape)
    phase_oracle = physical_field(new_physics, curr, f, shape, target_phase)
    delta = h1 - h0
    estimates = {
        "full_control_transport": full_anchor,
        "true_death_only": terms["surviving_anchor"],
        "true_birth_support_only": full_anchor + birth_physics,
        "true_death_and_birth_support": terms["surviving_anchor"] + birth_physics,
        "true_target_support_independent_physics": all_phys1,
        "true_target_support_physics_and_native_carrier_phase": phase_oracle,
        "true_support_and_true_field": terms["native_target"],
        "target_support_and_true_birth_field": terms["surviving_anchor"]
        + terms["native_births"],
    }
    denominator = max(energy(delta), 1e-24)
    values = {
        k: dict(
            error_energy=energy(x - h1),
            delta_nmse=energy(x - h1) / denominator,
            target_csi_nmse=energy(x - h1) / max(energy(h1), 1e-24),
            deployed_rate=deployed(h1, x),
        )
        for k, x in estimates.items()
    }
    pair_error = energy((all_phys1 - all_phys0) - delta)
    values["true_support_physics_both_endpoints"] = dict(
        error_energy=pair_error, delta_nmse=pair_error / denominator
    )
    return dict(
        delta_energy=denominator,
        normalized_delta_energy=denominator / max(energy(h0), 1e-24),
        records=dict(records),
        born_unique=len(new_unique),
        born_unique_certified=len(new_unique.intersection(new_physics)),
        ambiguous_birth_keys=len(born_ids & survived_ids),
        supported_control_keys=len(old_physics),
        supported_target_keys=len(new_physics),
        target_keys=len(curr),
        delay_length_error_p95_m=float(np.quantile(delay_error, 0.95))
        if delay_error
        else None,
        carrier_phase_error_p95_rad=float(np.quantile(phase_error, 0.95))
        if phase_error
        else None,
        methods=values,
    )


def run(out):
    _, folds = inventory(DEFAULT_ROOT)
    path, digest, items = folds["validation"]
    assert sha_file(path) == digest and not out.exists()
    scenes = DynamicScenes(ASSETS, "full64")
    cfg = scenes.configuration(items[0])
    begin = perf_counter()
    mesh = Mesh(cfg, FirstHit(DEFAULT_HIT), "full64")
    catalog = SpecularFaces(cfg, ASSETS)
    init = perf_counter() - begin
    f = frequency_offsets(cfg).astype(float)
    results = []
    with h5py.File(path, "r") as archive:
        for item in items:
            group = item["id"]
            cfg = scenes.configuration(item)
            rows = []
            for arm in MEMBERS:
                node = archive[group][arm]
                state = json.loads(node["physical_json"].asstr()[()])
                rays = keyed_rows([table_dict(x) for x in node["path_tables"].values()])
                physical = reconstruct(tuple(rays), state, cfg, catalog, mesh, f)
                rows.append((rays, state, node["H"][:, 0].astype(complex), physical))
            a = rows[0]
            for key, b in zip(MEMBERS[1:], rows[1:], strict=True):
                results.append(
                    dict(
                        group=group,
                        arm=key,
                        **contrast(a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3], f),
                    )
                )
            print(group, flush=True)
    write_json(
        out,
        dict(
            rows=results,
            init_s=init,
            scope="Oracle only. Multiplicity retained in truth; physical spectrum counts each certified finite identity once.",
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=STUDY / "oracle.json")
    run(p.parse_args().out)
