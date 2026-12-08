"""Fit a shared complex spectral readout from sparse, physically rendered tones."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import BarycentricInterpolator

from nwt_accel_pipeline import atomic_json
from pnwo_evaluate import aggregate, score


C = 299792458.0


class Transfer:
    def __init__(self, record, orders):
        tx, rx = int(record["dims"][1]), int(record["dims"][0])
        self.shape = (rx, tx)
        self.inverse = record["inverse"]
        self.freq = record["offsets"]
        self.channels = record["native"]
        self.tags = record["tags"].tolist()
        self.split = []
        self.anchor = np.full(tx * rx, np.inf)
        carrier = float(record["carrier"])
        for order in orders:
            key = f"o{order}_"
            if key + "link" not in record:
                continue
            by_order = {
                k.removeprefix(key): v for k, v in record.items() if k.startswith(key)
            }
            link, length = by_order["link"], by_order["length"]
            if order:
                wave = by_order["source"]
                for i in range(order):
                    if i:
                        wave = (by_order["transport"][:, i - 1] @ wave[..., None])[
                            ..., 0
                        ]
                    wave = wave * by_order["reflection"][:, i]
                scalar = np.sum(by_order["receiver"] * wave, axis=-1)
            else:
                scalar = by_order["direct"]
            carrier_wave = (
                C
                / (4 * np.pi * carrier * length)
                * scalar
                * np.exp(-2j * np.pi * (carrier / C) * length)
            )
            self.split.append((link, length, carrier_wave))
            np.minimum.at(self.anchor, link, length)
        self.anchor[~np.isfinite(self.anchor)] = 0.0
        self.reference = self.anchor.reshape(rx, tx)[:, self.inverse].transpose(1, 0, 2)

    def centered(self, tones):
        f = self.freq[tones]
        target = np.zeros((np.prod(self.shape), len(f)), complex)
        for links, length, phase0 in self.split:
            excess = length - self.anchor[links]
            values = phase0[:, None] * np.exp(
                -2j * np.pi * excess[:, None] / C * f[None, :]
            )
            np.add.at(target, links, values)
        return target.reshape(*self.shape, -1)[:, self.inverse].transpose(1, 0, 2, 3)

    def restore(self, centered):
        t = self.reference / C
        return centered * np.exp(
            -2j * np.pi * t[..., None] * self.freq[None, None, None, :]
        )


def anchors(f, n):
    middle = (f[-1] + f[0]) / 2
    points = middle + (f[-1] - middle) * np.cos(np.arange(n) * np.pi / (n - 1))
    picked = np.sort(np.argmin(abs(points[:, None] - f[None, :]), axis=1))
    if len(np.unique(picked)) != n:
        raise ValueError("Spectral anchors collided on discrete subcarriers")
    return picked


def load(folder, orders):
    samples = {}
    for src in sorted(folder.glob("*.npz")):
        with np.load(src, allow_pickle=False) as f:
            samples[src.stem] = Transfer(f, orders)
    if not samples:
        raise ValueError(f"No geometry packets in {folder}")
    return samples


def fit(samples, tones, prior, ridge=3e-9):
    gram = np.zeros((len(tones), len(tones)), complex)
    residual = np.zeros_like(prior, dtype=complex)
    for sample in samples.values():
        y = sample.centered(slice(None))
        x = y[..., tones]
        dx = x[1:] - x[:1]
        dy = y[1:] - y[:1]
        base = max(float(np.sum(abs(y[0]) ** 2)), 1e-30)
        for source, target, weight, minimum in (
            (x, y, 1.0, 0.0),
            (dx, dy, 0.5, 1e-9 * base),
        ):
            power = np.sum(abs(target) ** 2, axis=(1, 2, 3))
            scale = np.sqrt(weight / np.maximum(power + minimum, 1e-30))
            u = (source * scale[:, None, None, None]).reshape(-1, source.shape[-1])
            diff = ((target - source @ prior) * scale[:, None, None, None]).reshape(
                -1, target.shape[-1]
            )
            gram += u.conj().T @ u
            residual += u.conj().T @ diff
    factor = ridge * max(np.trace(gram).real / len(tones), 1e-30)
    learned = prior + np.linalg.solve(gram + factor * np.eye(len(tones)), residual)
    learned[:, tones] = np.eye(len(tones))
    return learned


def timeit(fn, repeats=5):
    times = []
    for _ in range(repeats):
        t = perf_counter()
        value = fn()
        times.append(perf_counter() - t)
    return value, float(np.median(times))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--evaluation-study", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--counts", type=int, nargs="+", default=[2, 4, 8])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    report = {}
    for scope, orders in [("all", (0, 1, 2, 3)), ("higher_orders", (2, 3))]:
        start = perf_counter()
        train = load(a.study / "train", orders)
        validation = load((a.evaluation_study or a.study) / "validation", orders)
        first = next(iter(train.values()))
        by_count = {}
        weights = {}
        for n in a.counts:
            tones = anchors(first.freq, n)
            prior = BarycentricInterpolator(first.freq[tones], np.eye(n))(first.freq).T
            learned = fit(train, tones, prior)
            weights.update({f"readout_{n}": learned, f"tones_{n}": tones})
            views = {}
            for name, v in validation.items():
                full, tf = timeit(lambda: v.restore(v.centered(slice(None))))
                fixed, t0 = timeit(lambda: v.restore(v.centered(tones) @ prior))
                predicted, t1 = timeit(lambda: v.restore(v.centered(tones) @ learned))
                config = score(
                    v.tags,
                    full,
                    {"interpolation": fixed, "trained": predicted},
                    7.32e-15,
                )
                result = {
                    "versus_resolved_geometry": aggregate({name: config}),
                    "timing_s": dict(
                        dense_full_phase=tf, polynomial_readout=t0, trained_readout=t1
                    ),
                }
                if scope == "all":
                    result["versus_native"] = aggregate(
                        {
                            name: score(
                                v.tags,
                                v.channels,
                                {
                                    "dense": full,
                                    "interpolation": fixed,
                                    "trained": predicted,
                                },
                                7.32e-15,
                            )
                        }
                    )
                views[name] = result
            by_count[str(n)] = dict(tones=tones.tolist(), folds=views)
        np.savez(a.out / f"{scope}-readouts.npz", **weights)
        report[scope] = dict(
            train_groups=list(train),
            validation_groups=list(validation),
            results=by_count,
            wall_s=perf_counter() - start,
        )
    atomic_json(a.out / "result.json", report)


if __name__ == "__main__":
    main()
