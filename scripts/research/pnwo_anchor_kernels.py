"""Equal-information aperture recovery and transport for archived observations."""

from pathlib import Path
from time import perf_counter
import argparse
import json
from collections import defaultdict

import h5py
import numpy as np

from nwt_group_store import sha_file
from pnwo_anchor_data import C, DEFAULT_ROOT, STUDY, inventory, read
from wiwo_ma.neural_sim.experiment import rates
from wiwo_ma.neural_sim.wave import field, rotations
from wiwo_ma.neural_sim_v3.native import write_json

PANELS = 16
PORTS = 4
FC = 2.8e9
LAMBDA = C / FC
DESIGNS = {1: (0,), 2: (0, 3), 3: (0, 1, 3)}


def carrier_factor(d):
    return d["carrier_factor"][..., None] * np.exp(
        -2j * np.pi * d["delay_s"][..., None] * d["offsets"]
    ).astype(np.complex64)


def residual(d):
    return d["H"] - carrier_factor(d) * d["direct"][..., None]


def ranges(source, target):
    s = source.reshape(PANELS, PORTS, 3)
    t = target.reshape(PANELS, PORTS, 3)
    return np.linalg.norm(t[:, :, None] - s[:, None], axis=-1)


def integrate(tau, offsets):
    width = tau[1] - tau[0]
    return np.exp(-2j * np.pi * tau[:, None] * offsets) * np.sinc(width * offsets)


def idw(distance, n):
    available = np.asarray(DESIGNS[n])
    distance = distance[:, :, available]
    raw = 1 / np.maximum(distance, 2e-5) ** 2
    return raw / raw.sum(axis=-1, keepdims=True)


def angular_kernel(distance):
    return np.sinc(2 * distance / LAMBDA)


def krige(source, target, n, empirical=None):
    known = np.asarray(DESIGNS[n])
    if empirical is None:
        kk = angular_kernel(ranges(source, source))[:, known][:, :, known]
        cross = angular_kernel(ranges(source, target))[:, :, known]
    else:
        kk = empirical[:, known][:, :, known]
        cross = empirical[:, :, known]
    return (
        np.linalg.solve(kk + np.eye(n)[None] * 0.025, cross.conj().swapaxes(-1, -2))
        .conj()
        .swapaxes(-1, -2)
    )


def anchor_ports(n):
    return np.array([p * 4 + i for p in range(16) for i in DESIGNS[n]])


def blend(x, w):
    # w [panel, query element, measured element], x [UE, panel*n, tone].
    return np.einsum(
        "uinf,ipn->uipf", x.reshape(40, PANELS, -1, x.shape[-1]), w
    ).reshape(40, 64, -1)


def deembed(samples, source_factor):
    return samples / source_factor


def optional_exact_anchors(out, measured, idx, source, current):
    if source["timestamp"] != current["timestamp"]:
        return out
    keep = (source["position"][idx] == current["position"][idx]).all(axis=1) & (
        source["angles"][idx] == current["angles"][idx]
    ).all(axis=1)
    out[:, idx[keep]] = measured[:, keep]
    return out


def empirical_covariance(paths):
    accum = np.zeros((16, 4, 4), complex)
    for d in paths:
        factor = carrier_factor(d)
        val = (
            (residual(d) / factor)[..., ::4]
            .reshape(3, 40, 16, 4, 16)
            .transpose(2, 0, 1, 4, 3)
            .reshape(16, -1, 4)
        )
        accum += np.einsum("pnq,pnk->pqk", val, val.conj())
    scales = np.diagonal(accum, axis1=1, axis2=2).real.mean(axis=1).clip(1e-20)
    eig, units = np.linalg.eigh(accum / scales[:, None, None])
    factor = units[..., -2:] * np.sqrt(eig[:, None, -2:].clip(0))
    return factor @ factor.conj().swapaxes(-1, -2)


def path_transport(source, query, n, offsets):
    """Transport the sampled angular-delay field at its measured ports only.

    Each record contributes once for that observed anchor. A known native
    carrier coefficient is advanced by the change in flight distance, and the
    original carrier phase is never applied again. Nearby panels are not mixed.
    """
    raw = source["rays"]
    available = np.asarray(DESIGNS[n])
    local = raw["tx"] % 4
    chosen = np.flatnonzero(np.isin(local, available))
    weight = idw(ranges(source["position"], query["position"]), n)
    old_R = rotations(source["angles"])
    new_R = rotations(query["angles"])
    out = np.zeros((40, 64, len(offsets)), complex)
    for dest in range(4):
        for first in range(0, len(chosen), 4096):
            rows = chosen[first : first + 4096]
            tx = raw["tx"][rows]
            other = 4 * (tx // 4) + dest
            direction = raw["direction"][rows].astype(float)
            displacement = query["position"][other] - source["position"][tx]
            change = -np.einsum("ij,ij->i", direction, displacement)
            delay = raw["delay"][rows].astype(float)
            d0 = delay * C
            ratio = d0 / (d0 + change).clip(0.01)
            zeros = np.zeros(len(tx), dtype=int)
            et0 = field("tr38901", "V", zeros, old_R[tx], direction)
            et1 = field("tr38901", "V", zeros, new_R[other], direction)
            # Scalar measured V/V field identifies only its existing projection.
            # No unknown cross-pol observation is inferred from a single scalar.
            polarization = (et0 * et1).sum(1) / np.sum(et0 * et0, axis=1).clip(1e-7)
            b = raw["coeff"][rows] * ratio * polarization
            b = b * weight[tx // 4, dest, np.searchsorted(available, tx % 4)]
            b = b * np.exp(-2j * np.pi * np.remainder(FC * change / C, 1.0))
            terms = b[:, None] * np.exp(
                -2j * np.pi * (delay + change / C)[:, None] * offsets
            )
            np.add.at(out, (raw["rx"][rows], other), terms)
    return out


def arm_record(d, arm, with_rays=False):
    tags = ("control", "joint", "opposite")
    r = dict(
        position=d["tx"][arm],
        angles=d[tags[arm] + "_angles"],
        timestamp=float(d["timestamp"]),
        factor=carrier_factor(d)[arm],
        direct=d["direct"][arm],
        total=d["H"][arm],
    )
    if with_rays:
        r["rays"] = {
            key: d[f"{tags[arm]}_{key}"]
            for key in ("rx", "tx", "delay", "coeff", "direction")
        }
    return r


def allocate_measured(row, selected, allocation):
    # Explicit interface boundary: the evaluators never receive the full query
    # action channel for shared Control or history protocols.
    return dict(
        position=row["position"],
        angles=row["angles"],
        timestamp=row["timestamp"],
        factor=row["factor"],
        measured=row["total"][:, selected].copy(),
        rays={k: v[allocation].copy() for k, v in row["rays"].items()}
        if "rays" in row
        else None,
    )


def methods(anchor, query, n, offsets, covariance, projection, with_cir=True):
    t0 = perf_counter()
    idx = anchor_ports(n)
    h = anchor["measured"]
    prior_src = anchor["direct"] * anchor["factor"]
    r0 = h - prior_src[:, idx]
    d0 = query["direct"][..., None] * query["factor"]
    distance = ranges(anchor["position"], query["position"])
    weights = idw(distance, n)
    z = deembed(r0, anchor["factor"][:, idx])
    pred, timing = {}, {}
    prep = perf_counter() - t0
    for name, eval_one in (
        ("spatial_IDW", lambda: blend(r0, weights)),
        ("Green_nearest_IDW", lambda: blend(z, weights) * query["factor"]),
        (
            "physical_GP_sinc",
            lambda: (
                blend(z, krige(anchor["position"], query["position"], n))
                * query["factor"]
            ),
        ),
        (
            "angular_delay_ridge",
            lambda: (
                (blend(z, krige(anchor["position"], query["position"], n)) @ projection)
                * query["factor"]
            ),
        ),
        (
            "training_SVD_covariance",
            lambda: (
                blend(z, krige(anchor["position"], query["position"], n, covariance))
                * query["factor"]
            ),
        ),
        ("native_angular_delay_CIR", lambda: path_transport(anchor, query, n, offsets)),
    ):
        if name == "native_angular_delay_CIR" and not with_cir:
            continue
        b = perf_counter()
        candidate = d0 + eval_one()
        pred[name] = optional_exact_anchors(candidate, h, idx, anchor, query)
        timing[name] = prep + perf_counter() - b
    return pred, timing


def ratio(a, b):
    return float(np.sum(np.abs(a - b) ** 2) / max(float(np.sum(np.abs(b) ** 2)), 1e-24))


def describe(values):
    if not values:
        return None
    return dict(
        n=len(values),
        median=float(np.median(values)),
        mean=float(np.mean(values)),
        p95=float(np.quantile(values, 0.95)),
    )


def phase95(a, b):
    mask = np.abs(b) > np.max(np.abs(b)) * 1e-3
    error = np.abs(np.angle(a[mask] * b[mask].conj()))
    error[a[mask] == 0] = np.pi
    return float(np.quantile(error, 0.95)) if len(error) else None


def deployed(truth, estimate):
    H = np.moveaxis(truth, -1, 0)
    G = np.moveaxis(estimate, -1, 0)
    w = G.conj() / np.linalg.norm(G, axis=-1, keepdims=True).clip(1e-15)
    mat = np.abs(H @ w.swapaxes(-1, -2)) ** 2 / H.shape[1]
    wanted = np.diagonal(mat, axis1=-2, axis2=-1)
    interference = np.maximum(mat.sum(-1) - wanted, 0)
    return float(np.log2(1 + wanted / (interference + 1e-8)).mean(axis=0).sum())


def selection(truth, pred, unseen):
    # Decision metrics retain every port. Held-out accuracy excludes the supplied
    # anchors, so measured elements cannot artificially improve recovery scores.
    ranking = [rates(p[:, None])[0] for p in pred]
    oracle = [rates(p[:, None])[0] for p in truth]
    choice = int(np.argmax(ranking))
    d0 = truth[1:] - truth[:1]
    d1 = pred[1:] - pred[:1]
    return dict(
        full_CSI=[ratio(p, y) for p, y in zip(pred, truth, strict=True)],
        unseen_CSI=[
            ratio(p[:, unseen], y[:, unseen]) for p, y in zip(pred, truth, strict=True)
        ],
        Delta_H=[ratio(p, y) for p, y in zip(d1, d0, strict=True)],
        unseen_Delta_H=[
            ratio(p[:, unseen], y[:, unseen]) for p, y in zip(d1, d0, strict=True)
        ],
        phase=[phase95(p, y) for p, y in zip(pred, truth, strict=True)],
        native_mrt_regret=max(oracle) - oracle[choice],
        deployed_mrt_rate=deployed(truth[choice], pred[choice]),
    )


def read_stack(base, split):
    folder = base / "pack" / split
    meta = read(folder / "manifest.json")
    results = []
    for k, checksum in sorted(meta["paths"].items()):
        p = folder / f"{k}.npz"
        if sha_file(p) != checksum:
            raise ValueError("Changed aperture dataset")
        with np.load(p, allow_pickle=False) as g:
            d = dict(g.items())
        d["group"] = k
        results.append(d)
    return results, meta


def benchmark(a):
    if (a.out / "anchor-sufficiency.json").exists():
        raise FileExistsError("Use a fresh output for a changed benchmark")
    t = perf_counter()
    train, tr = read_stack(a.out, "train")
    needed = {"H", "carrier_factor", "direct", "delay_s", "offsets"}
    cov = empirical_covariance([{k: d[k] for k in needed} for d in train])
    del train
    val, vr = read_stack(a.out, "validation")
    if tr["original_plan_sha256"] != vr["original_plan_sha256"]:
        raise ValueError("Data tiers have different provenance")
    t0 = perf_counter()
    basis = integrate(np.linspace(-20e-9, 1600e-9, 28), val[0]["offsets"])
    project = basis.conj().T @ np.linalg.solve(
        basis @ basis.conj().T + np.eye(len(basis)) * 0.06, basis
    )
    result = []
    last = {}
    for d in val:
        route = str(d["route"])
        all_arms = [arm_record(d, i, with_rays=True) for i in range(3)]
        history = last.get(route)
        for n in (1, 2, 3):
            idx = anchor_ports(n)
            unseen = np.setdiff1d(np.arange(64), idx)
            requests = [
                ("current_action_sparse", all_arms),
                ("shared_control", [all_arms[0]] * 3),
            ]
            if history is not None:
                requests.append(("historical_control", [history] * 3))
            for case, bases in requests:
                estimates = defaultdict(list)
                timings = defaultdict(float)
                for source, target in zip(bases, all_arms, strict=True):
                    b = perf_counter()
                    a0 = allocate_measured(
                        source, idx, np.isin(source["rays"]["tx"], idx)
                    )
                    a0["direct"] = source["direct"][..., None]
                    costly = perf_counter() - b
                    q0 = {k: v for k, v in target.items() if k not in ("total", "rays")}
                    pred, sec = methods(a0, q0, n, d["offsets"], cov, project)
                    for name, p in pred.items():
                        estimates[name].append(p)
                        timings[name] += costly + sec[name]
                for name, items in estimates.items():
                    result.append(
                        dict(
                            group=d["group"],
                            route=route,
                            event=str(d["event"]),
                            protocol=case,
                            anchors_per_panel=n,
                            method=name,
                            age_s=float(
                                all_arms[0]["timestamp"] - bases[0]["timestamp"]
                            ),
                            three_arm_wall_s=timings[name],
                            **selection(d["H"], np.stack(items), unseen),
                        )
                    )
        last[route] = all_arms[0]
        print("anchors", d["group"], flush=True)
    agg = defaultdict(list)
    for row in result:
        k = row["protocol"], row["anchors_per_panel"], row["method"]
        agg[k].append(row)
    summary = {}
    for (protocol, n, method), rows in agg.items():
        entry = {
            k: describe([j for r in rows for j in r[k] if j is not None])
            for k in ("full_CSI", "unseen_CSI", "Delta_H", "unseen_Delta_H", "phase")
        }
        for k in ("native_mrt_regret", "deployed_mrt_rate", "three_arm_wall_s"):
            entry[k] = describe([r[k] for r in rows])
        entry["groups"] = len(rows)
        summary.setdefault(protocol, {}).setdefault(str(n), {})[method] = entry
    ages = sorted(
        {
            (row["group"], row["age_s"])
            for row in result
            if row["protocol"] == "historical_control"
        }
    )
    aged = []
    for lo, hi in ((0, 0.15), (0.15, 0.45), (0.45, 2.0)):
        rows = [
            r
            for r in result
            if r["protocol"] == "historical_control"
            and r["anchors_per_panel"] == 2
            and r["method"] == "native_angular_delay_CIR"
            and lo < r["age_s"] <= hi
        ]
        if rows:
            aged.append(
                dict(
                    age_range=[lo, hi],
                    groups=len(rows),
                    CSI=describe([x for r in rows for x in r["unseen_CSI"]]),
                    Delta_H=describe([x for r in rows for x in r["Delta_H"]]),
                )
            )
    data, native = inventory(DEFAULT_ROOT)
    receipts = []
    with h5py.File(native["validation"][0]) as h:
        for d in val:
            raw = read_timing(h[d["group"]]["control"])
            receipts.append(raw["solver_s"])
    assert data["plan_sha256"] == vr["original_plan_sha256"]
    write_json(
        a.out / "anchor-sufficiency.json",
        dict(
            scope="Route-04/05 development only",
            validation_groups=len(val),
            histories=ages,
            native_full64_control_s=describe(receipts),
            train_covariance_s=t0 - t,
            benchmark_wall_s=perf_counter() - t,
            summary=summary,
            history_age=aged,
            information_boundary="Archived sparse observations only at declared ports. Native CIR baselines add angle-delay records at those ports. All timings exclude acquiring a new sparse native capture.",
            rows=result,
        ),
    )


def read_timing(node):
    return json.loads(node.attrs["timing"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=STUDY)
    benchmark(p.parse_args())


if __name__ == "__main__":
    main()
