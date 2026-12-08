"""Oracle-only coherent decomposition on native validation CIR pairs."""

import argparse
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

from nwt_group_store import table_dict
from pnwo_anchor_data import STUDY as V2, read
from pnwo_anchor_kernels import deployed
from pnwo_cir_capture import STUDY
from pnwo_dynamic_corpus import DEFAULT_ROOT, MEMBERS
from pnwo_dynamic_dataset import inventory
from wiwo_ma.neural_sim.wave import rotations, field
from wiwo_ma.neural_sim_v3.native import write_json

C = 299792458.0
FC = 2.8e9


def records(group, tag):
    rays = defaultdict(list)
    for dataset in group[tag]["path_tables"].values():
        d = table_dict(dataset)
        objects = read_names(d)
        for i, (u, t) in enumerate(zip(d["user"], d["tx_port"], strict=True)):
            order = int(np.count_nonzero(d["interaction_types"][i]))
            word = tuple(
                zip(
                    map(int, d["interaction_types"][i, :order]),
                    (objects[int(x)] for x in d["object_ids"][i, :order]),
                    strict=True,
                )
            )
            rays[(int(u), int(t), word)].append(
                (
                    float(d["delay_s"][i]),
                    complex(d["coefficient"][i]),
                    d["vertices"][i, :order].astype(float),
                    d["target_positions"][i].astype(float),
                )
            )
    return rays


def read_names(table):
    import json

    return {int(k): v for k, v in json.loads(str(table["object_map_json"])).items()}


def match(left, right):
    if not left or not right:
        return [], list(range(len(left))), list(range(len(right)))
    d = np.array(
        [
            [abs(a[0] - b[0]) * C + np.linalg.norm(a[2] - b[2]) for b in right]
            for a in left
        ]
    )
    ids = list(zip(*linear_sum_assignment(d), strict=True))
    pairs = [(i, j) for i, j in ids if d[i, j] < 0.25]
    return (
        pairs,
        sorted(set(range(len(left))) - {p[0] for p in pairs}),
        sorted(set(range(len(right))) - {p[1] for p in pairs}),
    )


def cfr(path, f):
    return path[1] * np.exp(-2j * np.pi * path[0] * f)


def transport(path, p, new, rot_old, rot_new, f):
    delay, coef, vertices, rx = path
    q = vertices[0] if len(vertices) else rx
    direction = q - p
    direction = direction / np.linalg.norm(direction)
    delta = -np.dot(direction, new - p)
    txfield = [
        field("tr38901", "V", np.array(0), r, direction) for r in (rot_old, rot_new)
    ]
    pol = (txfield[0] * txfield[1]).sum() / max(np.sum(txfield[0] ** 2), 1e-7)
    return (
        coef
        * delay
        * C
        / max(0.01, delay * C + delta)
        * pol
        * np.exp(-2j * np.pi * ((FC * delta / C) % 1 + (delay + delta / C) * f))
    )


def decompose(old, new, d, arm, pred, learned):
    ref = d["H"].astype(np.complex128)
    pred = pred.astype(np.complex128)
    delta = ref[arm] - ref[0]
    f = d["offsets"]
    X = {
        k: np.zeros_like(delta, dtype=np.complex128)
        for k in (
            "full_anchor",
            "true_survivors",
            "predicted_survivors",
            "true_phase",
            "deaths",
            "births",
            "old_deaths",
        )
    }
    angle0 = rotations(d["control_angles"])
    angle1 = rotations(d[MEMBERS[arm] + "_angles"])
    counts = dict(matched=0, born=0, died=0)
    lengths = []
    for key in old.keys() | new.keys():
        a, b = old.get(key, []), new.get(key, [])
        pairs, died, born = match(a, b)
        u, tx, _ = key
        p, q = d["tx"][[0, arm], tx]

        def move(x):
            return transport(x, p, q, angle0[tx], angle1[tx], f)

        for i, j in pairs:
            stage = move(a[i])
            X["predicted_survivors"][u, tx] += stage
            X["true_survivors"][u, tx] += cfr(b[j], f)
            diff = b[j][0] - a[i][0]
            lengths.append(
                abs(
                    diff * C
                    + np.dot((a[i][2][0] if len(a[i][2]) else a[i][3]) - p, q - p)
                    / np.linalg.norm((a[i][2][0] if len(a[i][2]) else a[i][3]) - p)
                )
            )
            X["true_phase"][u, tx] += cfr(
                (b[j][0], a[i][1] * np.exp(-2j * np.pi * (FC * diff % 1))), f
            )
        for i in died:
            X["deaths"][u, tx] += move(a[i])
            X["old_deaths"][u, tx] += cfr(a[i], f)
        for j in born:
            X["births"][u, tx] += cfr(b[j], f)
        counts["matched"] += len(pairs)
        counts["born"] += len(born)
        counts["died"] += len(died)
    X["full_anchor"] = X["predicted_survivors"] + X["deaths"]
    oracle = X["true_survivors"] + X["births"]
    np.testing.assert_allclose(oracle, ref[arm], rtol=4e-5, atol=4e-10)
    e = {
        "sparse_to_full_anchor_and_direct_model": pred[arm]
        - pred[0]
        - (X["full_anchor"] - ref[0]),
        "stable_transport_vs_true_delay_oracle": X["predicted_survivors"]
        - X["true_phase"],
        "stable_gain_after_true_delay": X["true_phase"] - X["true_survivors"],
        "falsely_retained_deaths": X["deaths"],
        "missing_births": -X["births"],
        "exported_cir_vs_native_cfr": oracle - ref[arm],
    }
    err = pred[arm] - pred[0] - delta
    np.testing.assert_allclose(sum(e.values()), err, rtol=0.001, atol=4e-10)
    norm = max(float(np.sum(abs(delta) ** 2)), 1e-24)
    energy = lambda x: float(np.sum(abs(x) ** 2) / norm)
    raw = pred[arm]
    truth = ref[arm]
    strength = np.sum(abs(truth) ** 2, axis=1)
    weak = strength < 1e-5 * strength.max(axis=0, keepdims=True)
    ghost = weak & (np.linalg.norm(raw, axis=1) > 1e-15)
    suppress = np.where(weak[:, None, :], 0j, raw)
    return dict(
        counts=counts,
        parts_nmse={k: energy(v) for k, v in e.items()},
        coherent_cross_nmse=energy(sum(e.values()))
        - sum(energy(v) for v in e.values()),
        total=energy(err),
        projected_stable_length_error_p95_m=float(np.quantile(lengths, 0.95))
        if lengths
        else None,
        oracle_full_control=energy(X["full_anchor"] - truth),
        oracle_full_control_target_support=energy(
            X["predicted_survivors"] + X["births"] - truth
        ),
        oracle_full_support_and_delay=energy(X["true_phase"] + X["births"] - truth),
        oracle_truth_residual=energy(oracle - truth),
        native_birth_field_relative_action_power=energy(X["births"]),
        native_death_field_relative_action_power=energy(X["old_deaths"]),
        false_streams=int(ghost.sum()),
        rate=deployed(truth, raw),
        rate_mute_true_weak_oracle=deployed(truth, suppress),
        rate_native=deployed(truth, truth),
        learned_rate=deployed(truth, learned[arm]),
        learned_false_streams=int(
            (weak & (np.linalg.norm(learned[arm], axis=1) > 1e-15)).sum()
        ),
        learned_rate_mute_true_weak_oracle=deployed(
            truth, np.where(weak[:, None, :], 0j, learned[arm])
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=STUDY / "oracles.json")
    a = p.parse_args()
    assert not a.out.exists()
    _, folds = inventory(DEFAULT_ROOT)
    archive, _, groups = folds["validation"]
    rows = []
    with h5py.File(archive, "r") as h:
        for item in groups:
            case = item["id"]
            with np.load(V2 / "pack" / "validation" / f"{case}.npz") as f:
                d = dict(f)
            with np.load(a.run / "validation" / f"{case}-tangent.npz") as f:
                pred = f["pred"]
            with np.load(a.run / "validation" / f"{case}-wave.npz") as f:
                learned = f["pred"]
            old = records(h[case], "control")
            for i, arm in enumerate(MEMBERS[1:], 1):
                row = decompose(old, records(h[case], arm), d, i, pred, learned)
                rows.append(dict(group=case, arm=arm, **row))
            print(case, flush=True)
    write_json(
        a.out,
        dict(
            rows=rows,
            match="Ordered object and interaction identity per link; nearest vertex/delay assignment, 0.25 m joint tolerance",
            diagnostic="Oracle inputs are not valid online information.",
        ),
    )


if __name__ == "__main__":
    main()
