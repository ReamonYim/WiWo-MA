"""CPU inference for the same order-shared environment closure used in Torch."""

import numpy as np

from pnwo_spatial_transport import render
from wiwo_ma.neural_sim.wave import propagation


def context(field):
    x = field["features"]
    index = field["row"]
    states, receivers, ports, _ = field["base"].shape
    count = states * receivers
    groups = index // ports
    populations = np.maximum(np.bincount(groups, minlength=count), 1)
    reduced = np.zeros((count, x.shape[1]), float)
    np.add.at(reduced, groups, x)
    strength = (
        field["raw_coeff"]
        * propagation(field["raw_length"], field["carrier"], np.zeros(1))[:, 0]
    )
    coherent = np.bincount(
        index, strength.real, minlength=count * ports
    ) + 1j * np.bincount(index, strength.imag, minlength=count * ports)
    total = np.bincount(index, abs(strength), minlength=count * ports).reshape(
        count, ports
    )
    phase = abs(coherent.reshape(count, ports)).sum(1)
    magnitude = total.sum(1)
    values = np.column_stack(
        (
            np.log1p(1000 * magnitude),
            np.log1p(1000 * phase),
            phase / np.maximum(magnitude, 1e-30),
            (total > 0).mean(1),
            np.log1p(populations),
        )
    )
    return np.column_stack((reduced / populations[:, None], values)), groups


def network(field, weights, kind, prepared=None):
    c, groups = context(field) if prepared is None else prepared

    def affine(name, value):
        return (
            value @ weights[f"{kind}_{name}.weight"].T + weights[f"{kind}_{name}.bias"]
        )

    x = ((field["features"] - weights["cal_x_mean"]) / weights["cal_x_std"]).astype(
        np.float32
    )
    c = ((c - weights["cal_ctx_mean"]) / weights["cal_ctx_std"]).astype(np.float32)
    path = field["bounces"].astype(np.float32)
    h = np.tanh(affine("launch", x))
    scatter = 0.5 * np.tanh(affine("deposit", path))
    coupled = 1 + 0.25 * np.tanh(affine("coupling", path))
    for j in range(3):
        h = np.where(
            (field["modes"][:, 1] > j)[:, None], h * coupled[:, j] + scatter[:, j], h
        )
    e = np.tanh(affine("environment.0", c))
    e = np.tanh(affine("environment.2", e))
    e = affine("environment.4", e)
    return affine("output", np.tanh(h + e[groups]))


def synth(field, h, kind):
    h = h.astype(float)
    gain = 2 / (1 + np.exp(-h[:, 0]))
    angle = np.tanh(h[:, 1])
    if kind == "data":
        return render(field, gain * np.exp(0.5j * np.pi * angle), raw=True)
    return render(field, gain, angle * (299792458.0 / (4 * field["carrier"])))
