"""Physically sampled panel ports with learned high-order complex modal readout."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import qr

from nwt_accel_pipeline import atomic_json
from nwt_production import RUN_ROOT
from pnwo_geometry import read_groups
from pnwo_spectral_baselines import quality
from pnwo_v2_geometry import physical

C = 299792458.0


def signal(packet):
    waves = physical(packet)
    return waves["o2"] + waves["o3"], waves["o0"] + waves["o1"]


def anchor(states, carrier, offsets):
    tx = np.asarray([s["tx_port_positions"] for s in states])
    rx = np.asarray([s["rx_port_positions"] for s in states])
    distance = np.linalg.norm(rx[:, :, None] - tx[:, None], axis=-1)
    return np.exp(2j * np.pi * distance[..., None] / C * (carrier + offsets))


def panel_map(state):
    ids = np.asarray(state["tx_port_map"])
    # Each contiguous quartet is one physical panel, arranged by element id.
    by_panel = {}
    for i, (bs, panel, element, pol) in enumerate(ids):
        by_panel.setdefault((bs, panel), []).append((element, pol, i))
    return np.array(
        [[i for _, _, i in sorted(ports)] for _, ports in sorted(by_panel.items())]
    )


def model_inputs(folder, groups):
    for src in sorted(folder.glob("*.npz")):
        cfg, tags, states, _ = groups[src.stem]
        with np.load(src, allow_pickle=False) as f:
            p = dict(f.items())
        if p["tags"].tolist() != tags:
            raise ValueError("Packet tags disagree with the archived physical timeline")
        yields = signal(p)
        phase = anchor(states, p["carrier"], p["offsets"])
        panel = panel_map(states[0])
        yield src.stem, panel, phase, yields, cfg


def covariance(samples):
    panels = next(iter(samples.values()))[0]
    gram = np.zeros((len(panels), panels.shape[1], panels.shape[1]), complex)
    for _, sample in samples.items():
        geometry, phase, (high, _), _ = sample
        field = (high * phase)[..., geometry, :]
        for q in (field, field[1:] - field[:1]):
            # Aggregate over action, RX and frequency, preserving physical panel.
            flat = q.transpose(2, 0, 1, 4, 3).reshape(len(panels), -1, panels.shape[1])
            power = np.einsum("pkt,pkt->p", flat.conj(), flat).real
            gram += np.einsum("pkt,pks->pts", flat.conj(), flat) / np.maximum(
                power[:, None, None], 1e-30
            )
    return gram


def fit_ports(panels, gram, n):
    picks = []
    modes = []
    ridge = []
    eig, u = np.linalg.eigh(gram)
    for i, g in enumerate(gram):
        basis = u[i, :, ::-1].conj().T[:n]
        _, _, order = qr(basis, pivoting=True)
        take = np.sort(order[:n])
        w = np.linalg.pinv(basis[:, take], rcond=1e-11) @ basis
        h = g[np.ix_(take, take)]
        strength = 1e-11 * max(np.trace(h).real / n, 1e-30)
        m = np.linalg.solve(h + strength * np.eye(n), g[take])
        m[:, take] = np.eye(n)
        w[:, take] = np.eye(n)
        picks.append(take)
        ridge.append(m)
        modes.append(w)
    idx = np.array(picks)
    return (
        panels[np.arange(len(idx))[:, None], idx],
        np.array(modes),
        np.array(ridge),
        eig[..., ::-1],
    )


def decode(sparse, phase, panels, ports, matrix):
    normalized = (sparse * phase[:, :, ports.ravel(), :]).reshape(
        *sparse.shape[:2], *ports.shape, -1
    )
    decoded = np.einsum("abpsf,pst->abptf", normalized, matrix)
    out = np.empty_like(phase)
    out[:, :, panels.ravel(), :] = decoded.reshape(*out.shape)
    return out * phase.conj()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-study", type=Path, required=True)
    p.add_argument("--validation-study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    folds = {
        k: read_groups(RUN_ROOT, "full64", k, with_channels=False)[0]
        for k in ("train", "validation")
    }
    start = perf_counter()
    train = {
        k: (panel, phase, h, cfg)
        for k, panel, phase, h, cfg in model_inputs(
            a.train_study / "train", folds["train"]
        )
    }
    gram = covariance(train)
    offline = perf_counter() - start
    validation = {}
    for name, panel, phase, (high, other), _ in model_inputs(
        a.validation_study / "validation", folds["validation"]
    ):
        result = {}
        for n in (1, 2, 3, 4):
            ports, svd, learned, eig = fit_ports(panel, gram, n)
            row = {}
            sensed = high[:, :, ports.ravel(), :]
            fixed = np.full_like(learned, 1 / n)
            for i, (mapping, measured) in enumerate(zip(panel, ports, strict=True)):
                fixed[i, :, np.searchsorted(mapping, measured)] = np.eye(n)
            for label, op in (
                ("fixed_plane", fixed),
                ("modal_SVD", svd),
                ("trained", learned),
            ):
                start = perf_counter()
                pred = decode(sensed, phase, panel, ports, op)
                cost = perf_counter() - start
                row[label] = dict(
                    high=quality(pred, high),
                    all=quality(pred + other, high + other),
                    cpu_readout_s=cost,
                )
            if n == 4:
                np.testing.assert_allclose(pred, high, rtol=1e-11, atol=2e-16)
            row["physical_ports"] = ports.tolist()
            result[str(n)] = row
            np.savez(
                a.out / f"ports-{n}.npz",
                panels=panel,
                selected=ports,
                learned=learned,
                svd=svd,
            )
        validation[name] = result
    normalized = np.maximum(eig, 0) / np.maximum(
        np.maximum(eig, 0).sum(1, keepdims=True), 1e-30
    )
    atomic_json(
        a.out / "result.json",
        dict(
            offline_covariance_s=offline,
            train_groups=list(train),
            validation=validation,
            singular_energy_fraction_by_panel=normalized.tolist(),
            median_effective_rank_99=float(
                np.median(1 + (np.cumsum(normalized, axis=1) < 0.99).sum(1))
            ),
            scope="High-order TE/TM operator trained on dense physical packets only; no native labels.",
        ),
    )


if __name__ == "__main__":
    main()
