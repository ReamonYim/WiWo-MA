"""Trainable geometry certificates and Full64 support evaluation."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from scipy.spatial import cKDTree

from nwt_group_store import sha_file, table_dict
from nwt_native_support import SpecularFaces
from pnwo_anchor_kernels import deployed, ratio, phase95
from pnwo_cir_capture import STUDY as V3, ARM_NAMES, ports, read
from pnwo_cir_oracle import match, cfr
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, MEMBERS, DynamicScenes
from pnwo_dynamic_dataset import DEFAULT_HIT, inventory
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import keyed_rows
from pnwo_support_graph import (
    CandidateGraph,
    BUDGET,
    TOLERANCE_M,
    validated,
    synthesize,
)
from pnwo_support_oracle import coarse, energy
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import frequency_offsets


def data(split):
    scenes = DynamicScenes(ASSETS, "full64")
    if split == "pilot":
        for i in range(4):
            path = V3 / f"native-lane-{i}"
            run = read(path / "run.json")
            assert run["group"]["split"] == "development"
            cfg = scenes.configuration(run["group"])
            states = [read(path / f"physical-{tag}.json") for tag in ARM_NAMES]
            full = []
            h = []
            for tag in ARM_NAMES:
                folder = path / f"{tag}-4"
                capture = run["captures"][f"{tag}-4"]
                assert sha_file(folder / "channel.npz") == capture["CSI_sha256"]
                tabs = []
                for filename, p in capture["paths"].items():
                    assert sha_file(folder / filename) == p["sha256"]
                    with np.load(folder / filename, allow_pickle=False) as f:
                        tabs.append(dict(f))
                full.append(keyed_rows(tabs))
                with np.load(folder / "channel.npz", allow_pickle=False) as f:
                    h.append(f["H"][:, 0])
            sparse = []
            folder = path / "control-2"
            for filename, p in run["captures"]["control-2"]["paths"].items():
                assert sha_file(folder / filename) == p["sha256"]
                with np.load(folder / filename, allow_pickle=False) as f:
                    v = dict(f)
                v["tx_port"] = ports(2)[v["tx_port"]]
                sparse.append(v)
            yield (
                run["group"]["id"],
                cfg,
                states,
                full,
                np.stack(h),
                keyed_rows(sparse),
                None,
            )
        return
    _, folds = inventory(DEFAULT_ROOT)
    path, digest, rows = folds[split]
    assert sha_file(path) == digest
    with h5py.File(path, "r") as arc:
        for row in rows:
            if split == "train" and row["step"] not in (0, 2, 4):
                continue
            group = row["id"]
            cfg = scenes.configuration(row)
            nodes = [arc[group][a] for a in MEMBERS]
            states = [json.loads(n["physical_json"].asstr()[()]) for n in nodes]
            raw = [
                keyed_rows([table_dict(x) for x in n["path_tables"].values()])
                for n in nodes
            ]
            h = np.stack([n["H"][:, 0] for n in nodes])
            anchor = {k: v for k, v in raw[0].items() if k[0][2] % 4 in (0, 3)}
            tangent = (
                V3 / "l40-fit-v3" / "validation" / f"{group}-tangent.npz"
                if split == "validation"
                else None
            )
            yield group, cfg, states, raw, h, anchor, tangent


def certificates(graph, fields):
    real = defaultdict(float)
    if fields:
        for u, w, g in zip(fields["u"], fields["plane"], fields["gain"], strict=True):
            real[int(u), tuple(w[w >= 0].tolist())] += float(abs(g) ** 2)
    return np.array([real[key] for key in graph.rows], np.float64)


def build(split, out):
    out.mkdir(parents=True, exist_ok=False)
    mesh = None
    for case, cfg, states, _, _, anchor, _ in data(split):
        if mesh is None:
            mesh = Mesh(cfg, FirstHit(DEFAULT_HIT), "full64")
            graph = CandidateGraph(mesh, SpecularFaces(cfg, ASSETS))
        g = graph.propose(states, anchor)
        all_routes, _ = g.selected(g.rank, budget=len(g.rows))
        fields, _, ledger = validated(g.scene, all_routes, states, cfg)
        target = certificates(g, fields)
        ids = np.array([u for u, w in g.rows])
        np.savez(
            out / f"{case}.npz",
            x=g.raw,
            physics=g.physics,
            users=ids,
            energy=target,
            heuristic=g.rank,
        )
        print(
            case,
            len(ids),
            int((target > 0).sum()),
            round(ledger["seconds"], 3),
            flush=True,
        )


def births(old, new):
    a, b = coarse(old), coarse(new)
    found = []
    for k, rows in b.items():
        history = a.get(k, [])
        _, _, arrivals = match([r[0] for r in history], [r[0] for r in rows])
        for i in arrivals:
            found.append(rows[i])
    return found


def support_metrics(fields, pos, raw, shape, f):
    lookup = defaultdict(list)
    total_native = float(
        sum(abs(ray[2]) ** 2 for values in raw[0].values() for ray in values)
    )
    if fields:
        for u, tx, order, v in zip(
            fields["u"], fields["tx"], fields["order"], fields["points"], strict=True
        ):
            lookup[int(u), int(tx), int(order)].append(v[:order].flatten())
    trees = {k: cKDTree(v) for k, v in lookup.items()}
    rows = []
    for arm in range(1, len(raw)):
        omitted = np.zeros(shape, complex)
        birth_total = 0.0
        covered = 0.0
        count = 0
        number = 0
        observed = births(raw[0], raw[arm])
        for ray, (link, word) in observed:
            u, _, t = link
            order = len(word)
            if not order:
                # Report reflected births separately. LOS visibility is exact.
                continue
            power = float(abs(ray[1]) ** 2)
            birth_total += power
            number += 1
            key = u, int(pos[arm, t]), order
            good = key in trees and trees[key].query(ray[2].flatten())[
                0
            ] <= TOLERANCE_M * np.sqrt(order)
            if good:
                covered += power
                count += 1
            else:
                omitted[u, t] += cfr(ray, f)
        rows.append(
            dict(
                count=number,
                matched=count,
                birth_energy=birth_total,
                covered_energy=covered,
                omission_coherent_energy=energy(omitted),
                control_raw_path_energy=total_native,
            )
        )
    return rows


def quantitative(h, target):
    from wiwo_ma.neural_sim.experiment import rates

    value = []
    hits = []
    power = []
    for i in range(1, len(h)):
        x = h[i] - h[0]
        y = target[i] - target[0]
        value.append(ratio(x, y))
        hits.append(energy(x - y))
        power.append(energy(y))
    reference = np.array([rates(p[:, None])[0] for p in target])
    guess = np.array([rates(p[:, None])[0] for p in h])
    selected = int(guess.argmax())
    weak = np.sum(abs(target[selected]) ** 2, axis=1)
    ghost = (weak < 1e-5 * weak.max(0, keepdims=True)) & (
        np.linalg.norm(h[selected], axis=1) > 1e-15
    )
    t = target[selected].transpose(2, 0, 1)
    g = h[selected].transpose(2, 0, 1)
    w = g.conj() / np.linalg.norm(g, axis=-1, keepdims=True).clip(1e-15)
    coupling = abs(t @ w.swapaxes(-1, -2)) ** 2 / h.shape[1]
    forbidden = coupling * ghost.T[:, None]
    i = np.arange(40)
    forbidden[:, i, i] = 0
    return dict(
        csi_nmse=[ratio(x, y) for x, y in zip(h, target, strict=True)],
        delta_nmse=value,
        error_energy=hits,
        delta_energy=power,
        phase_p95=[phase95(x, y) for x, y in zip(h, target, strict=True)],
        rate=deployed(target[selected], h[selected]),
        regret=float(reference.max() - reference[selected]),
        weak_false_streams=int(ghost.sum()),
        weak_interference_power=float(forbidden.sum()),
    )


def evaluate(split, pack, score, out):
    if out.exists():
        raise FileExistsError(out)
    mesh = None
    rows = []
    for case, cfg, states, raw, h, anchor, tangent in data(split):
        init = perf_counter()
        if mesh is None:
            mesh = Mesh(cfg, FirstHit(DEFAULT_HIT), "full64")
            graph = CandidateGraph(mesh, SpecularFaces(cfg, ASSETS))
        scene_init_s = perf_counter() - init
        g = graph.propose(states, anchor)
        feature = g.feature_s
        with np.load(pack / f"{case}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["x"], g.raw)
            np.testing.assert_array_equal(z["physics"], g.physics)
        with np.load(score / f"{case}.npz", allow_pickle=False) as s:
            logits = {k: s[k] for k in ("data", "physical")}
            score_s = {k: float(s[k + "_seconds"]) for k in logits}
        variants = dict(
            local=g.history,
            heuristic=g.selected(g.rank)[0],
            exhaustive_local=g.selected(g.rank, budget=len(g.rows))[0],
        )
        variants.update({k: g.selected(v)[0] for k, v in logits.items()})
        start = perf_counter()
        scan = g.scene.discover(
            np.asarray(states[0]["tx_port_positions"]).mean(0),
            np.asarray(states[0]["rx_port_positions"]),
            128,
            5.0,
            actor_aims=32,
        )
        scan = [
            per | known
            for per, known in zip(scan, variants["exhaustive_local"], strict=True)
        ]
        scan_s = perf_counter() - start
        variants["global_reference_search"] = scan
        freq = frequency_offsets(cfg)
        result = {}
        for k, choice in variants.items():
            bank, idx, timing = validated(g.scene, choice, states, cfg)
            pred, readout = synthesize(bank, idx, cfg, states, g.mesh)
            result[k] = dict(
                **quantitative(pred, h),
                **timing,
                readout_s=readout,
                score_s=score_s.get(k, 0),
                discovery_s=scan_s if k == "global_reference_search" else 0,
                births=support_metrics(bank, idx, raw, h.shape[1:], freq),
            )
        if tangent:
            with np.load(tangent, allow_pickle=False) as p:
                result["historical_cir"] = quantitative(p["pred"], h)
        rows.append(
            dict(
                group=case,
                scene_init_s=scene_init_s,
                features_s=feature,
                variants=result,
            )
        )
        print(case, {k: round(r["rate"], 3) for k, r in result.items()}, flush=True)
    write_json(out, dict(budget=BUDGET, scope=split, rows=rows))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("build", "evaluate"))
    p.add_argument("--fold", choices=("train", "validation", "pilot"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pack", type=Path)
    p.add_argument("--score", type=Path)
    a = p.parse_args()
    if a.command == "build":
        build(a.fold, a.out)
    else:
        if a.fold == "train":
            raise ValueError(
                "Evaluation requires independent validation or development pilot"
            )
        evaluate(a.fold, a.pack, a.score, a.out)
