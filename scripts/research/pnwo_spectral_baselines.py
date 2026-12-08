"""Benchmark direct spectra, recurrence, FFT gridding and physical/learned subspaces."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import BarycentricInterpolator

from nwt_accel_pipeline import atomic_json
from pnwo_high_order_compression import C, Transfer, anchors, fit, timeit
from wiwo_ma.neural_sim.wave import slab


def packed(path, orders, bandwidth=1.0, carrier=None, excess=1.0):
    with np.load(path, allow_pickle=False) as f:
        row = dict(f.items())
    row["offsets"] = row["offsets"] * bandwidth
    if carrier is not None:
        row["carrier"] = np.asarray(carrier)
        for i in (1, 2, 3):
            p = f"o{i}_"
            if p + "features" not in row:
                continue
            feature = row[p + "features"]
            te, tm = slab(
                feature[..., 4],
                np.expm1(feature[..., 0]),
                np.expm1(feature[..., 1]),
                feature[..., 2],
                carrier,
            )
            row[p + "reflection"] = np.stack([te, tm], axis=-1) * np.sqrt(
                np.maximum(0.0, 1 - feature[..., 3:4] ** 2)
            )
    return Spectrum(row, orders, excess)


class Spectrum(Transfer):
    def __init__(self, row, orders, excess):
        super().__init__(row, orders)
        self.links = np.concatenate([k for k, _, _ in self.split])
        self.delays = np.concatenate(
            [(length - self.anchor[k]) * excess / C for k, length, _ in self.split]
        )
        self.amplitude = np.concatenate([v for _, _, v in self.split])
        self.n = np.prod(self.shape)
        self.phase_restore = np.exp(
            -2j * np.pi * self.anchor[:, None] / C * self.freq[None]
        )

    def gather(self, x):
        return x.reshape(*self.shape, -1)[:, self.inverse].transpose(1, 0, 2, 3)

    def fold(self, v):
        return np.bincount(
            self.links, weights=v.real, minlength=self.n
        ) + 1j * np.bincount(self.links, weights=v.imag, minlength=self.n)

    def centered(self, tones):
        index = np.arange(len(self.freq))[tones]
        return self.gather(self.vectorized(index))

    def vectorized(self, tones):
        # Direct nonuniform Fourier sum, grouped by link with a single scatter.
        f = self.freq[tones]
        values = self.amplitude[:, None] * np.exp(
            -2j * np.pi * self.delays[:, None] * f[None, :]
        )
        bins = (len(f) * self.links[:, None] + np.arange(len(f))).ravel()
        return (
            np.bincount(bins, weights=values.real.ravel(), minlength=self.n * len(f))
            + 1j
            * np.bincount(bins, weights=values.imag.ravel(), minlength=self.n * len(f))
        ).reshape(self.n, -1)

    def direct(self):
        f = self.freq
        by_link = np.zeros((self.n, len(f)), complex)
        for j, tone in enumerate(f):
            by_link[:, j] = self.fold(
                self.amplitude * np.exp(-2j * np.pi * self.delays * tone)
            )
        return by_link

    def recurrence(self):
        delta_f = self.freq[1] - self.freq[0]
        phase = np.exp(-2j * np.pi * self.delays * delta_f)
        current = self.amplitude * np.exp(-2j * np.pi * self.delays * self.freq[0])
        out = np.empty((self.n, len(self.freq)), complex)
        for j in range(len(self.freq)):
            out[:, j] = self.fold(current)
            current *= phase
        return out

    def fft_grid(self, size=256, degree=4):
        # Type-1 gridding with explicit Taylor corrections for off-grid delay.
        if size < len(self.freq):
            raise ValueError("FFT grid too small")
        angle = (self.freq[1] - self.freq[0]) * self.delays
        grid = np.rint(size * angle).astype(int)
        residue = -2j * np.pi * (angle - grid / size)
        values = self.amplitude * np.exp(-2j * np.pi * self.freq[0] * self.delays)
        slot = self.links * size + grid % size
        coefs = np.arange(len(self.freq))
        out = np.zeros((self.n, len(self.freq)), complex)
        for j in range(degree + 1):
            re = np.bincount(slot, weights=values.real, minlength=self.n * size)
            im = np.bincount(slot, weights=values.imag, minlength=self.n * size)
            values = values * residue / (j + 1)
            out += (
                np.fft.fft((re + 1j * im).reshape(self.n, size), axis=1)[
                    :, : len(coefs)
                ]
                * coefs**j
            )
        return out

    def output(self, centered):
        return self.gather(centered * self.phase_restore)


def quality(x, y):
    err = np.linalg.norm((x - y).reshape(len(y), -1), axis=1) ** 2 / np.maximum(
        np.linalg.norm(y.reshape(len(y), -1), axis=1) ** 2, 1e-30
    )
    d = x[1:] - x[:1]
    true = y[1:] - y[:1]
    delta = np.linalg.norm((d - true).reshape(len(d), -1), axis=1) ** 2 / np.maximum(
        np.linalg.norm(true.reshape(len(d), -1), axis=1) ** 2, 1e-30
    )
    significant = abs(y) > np.max(abs(y), axis=(1, 2, 3), keepdims=True) * 1e-3
    phase = np.angle(x[significant] * y[significant].conj())
    return dict(
        CSI_NMSE_median=float(np.median(err)),
        delta_NMSE_median=float(np.median(delta)),
        phase_abs_p95_rad=float(np.quantile(abs(phase), 0.95)) if len(phase) else None,
    )


def measure(model, fn, target):
    value, seconds = timeit(lambda: model.output(fn()), repeats=3)
    return dict(**quality(value, target), cpu_seconds=seconds)


def eigengram(samples):
    covariance = np.zeros((64, 64), complex)
    for sample in samples.values():
        y = sample.centered(slice(None))
        for x in (y, y[1:] - y[:1]):
            x = x.reshape(-1, 64)
            covariance += x.conj().T @ x / max(np.linalg.norm(x) ** 2, 1e-30)
    return np.linalg.eigh(covariance)[1][:, ::-1].conj().T


def lift(basis, points):
    return np.linalg.pinv(basis[:, points], rcond=1e-11) @ basis


def save_device_packet(path, model, target, weights, delay_basis):
    readouts = {}
    for n, (tones, poly, learned, svd) in weights.items():
        entries = dict(
            tones=tones,
            poly=poly,
            learned=learned,
            svd=svd,
            fixed=lift(delay_basis[:n], tones),
        )
        readouts.update({f"{name}_{n}": v for name, v in entries.items()})
    np.savez(
        path,
        dimensions=model.shape,
        frequency=model.freq,
        amplitude=model.amplitude,
        delay=model.delays,
        link=model.links,
        phase=model.phase_restore,
        inverse=model.inverse,
        target=target,
        **readouts,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--validation", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    baseline = {}
    for scope, orders in [("all", (0, 1, 2, 3)), ("high", (2, 3))]:
        packed_at = perf_counter()
        train = {p.stem: packed(p, orders) for p in sorted(a.train.glob("*.npz"))}
        dt = perf_counter() - packed_at
        model_time = perf_counter()
        basis = eigengram(train)
        svd_s = perf_counter() - model_time
        f = next(iter(train.values())).freq
        weights = {}
        fit_s = {}
        for n in (2, 4, 8, 16):
            sel = anchors(f, n)
            poly = BarycentricInterpolator(f[sel], np.eye(n))(f).T
            t = perf_counter()
            weights[n] = (sel, poly, fit(train, sel, poly), lift(basis[:n], sel))
            fit_s[n] = perf_counter() - t
        report = {}
        for label, band, c0, delay in [
            ("nominal", 1.0, None, 1.0),
            ("wide_4x", 4.0, None, 1.0),
            ("wide_16x", 16.0, None, 1.0),
            ("center_2p4GHz", 1.0, 2.4e9, 1.0),
            ("center_3p6GHz", 1.0, 3.6e9, 1.0),
            ("excess_delay_4x", 1.0, None, 4.0),
        ]:
            # Fixed low-rank basis over a prespecified one-microsecond excess window.
            val = packed(a.validation, orders, band, c0, delay)
            target = val.output(val.direct())
            _, _, fixed = np.linalg.svd(
                np.exp(
                    -2j * np.pi * np.linspace(0, 1e-6, 256)[:, None] * val.freq[None]
                ),
                full_matrices=False,
            )
            if scope == "all" and label == "nominal":
                save_device_packet(
                    a.out / "device-nominal-all.npz", val, target, weights, fixed
                )
            base = {
                "direct_analytic": measure(val, val.direct, target),
                "vectorized_CIR_CFR": measure(
                    val, lambda: val.vectorized(np.arange(64)), target
                ),
                "phase_recurrence": measure(val, val.recurrence, target),
                "gridded_fft256_degree4": measure(val, val.fft_grid, target),
            }
            by_rank = {}
            for n, (sel, poly, learned, svd) in weights.items():
                by_rank[n] = {}
                for name, op in [
                    ("fixed_delay_subspace", lift(fixed[:n], sel)),
                    ("training_SVD", svd),
                    ("interpolation", poly),
                    ("learned", learned),
                ]:
                    by_rank[n][name] = measure(
                        val, lambda op=op, sel=sel: val.vectorized(sel) @ op, target
                    )
            report[label] = dict(
                full=base,
                anchors=by_rank,
                max_excess_delay_ns=float(val.delays.max(initial=0) * 1e9),
                weights_frozen_at_nominal_band=True,
            )
            print(scope, label, flush=True)
        baseline[scope] = dict(
            packet_prep_s=dt, svd_training_s=svd_s, ridge_training_s=fit_s, study=report
        )
        np.savez(
            a.out / f"{scope}-weights.npz",
            **{
                f"{method}_{n}": value
                for n, entries in weights.items()
                for method, value in zip(
                    ("tones", "poly", "learned", "svd"), entries, strict=True
                )
            },
        )
    atomic_json(
        a.out / "result.json",
        dict(
            scope="same geometry; non-nominal carrier uses exact propagation and slab with frozen constitutive material parameters",
            CPU=True,
            L40=False,
            synthesis=baseline,
        ),
    )


if __name__ == "__main__":
    main()
