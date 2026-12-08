"""Device parity for the new second/third order Jones cascade and spectral readout."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch


C = 299792458.0


def render(packet, tone, readout, device):
    tx, rx = int(packet["dims"][1]), int(packet["dims"][0])
    p = {
        k: torch.as_tensor(v, device=device)
        for k, v in packet.items()
        if k not in ("tags", "native")
    }
    carrier, frequency = p["carrier"], p["offsets"]
    anchor = torch.full((rx * tx,), float("inf"), device=device, dtype=torch.float64)
    solved = []
    for order in (2, 3):
        key = f"o{order}_"
        if key + "link" not in p:
            continue
        link, length = p[key + "link"].long(), p[key + "length"]
        wave = p[key + "source"].to(torch.complex128)
        for i in range(order):
            if i:
                wave = (
                    p[key + "transport"][:, i - 1].to(torch.complex128)
                    @ wave[..., None]
                )[..., 0]
            wave = wave * p[key + "reflection"][:, i]
        value = (p[key + "receiver"] * wave).sum(-1)
        amplitude = (
            C
            / (4 * np.pi * carrier * length)
            * value
            * torch.exp(-2j * np.pi * (carrier / C) * length)
        )
        anchor.scatter_reduce_(0, link, length, reduce="amin", include_self=True)
        solved.append((link, length, amplitude))
    anchor = torch.where(torch.isfinite(anchor), anchor, 0.0)
    inverse = p["inverse"].long()
    phase = torch.exp(-2j * np.pi * anchor[:, None] / C * frequency[None, :])
    waves = {}
    for label, f in [("dense", frequency), ("compressed", frequency[tone])]:
        raw = torch.zeros((rx * tx, len(f)), device=device, dtype=torch.complex128)
        for link, length, amplitude in solved:
            val = amplitude[:, None] * torch.exp(
                -2j * np.pi * (length - anchor[link])[:, None] / C * f[None, :]
            )
            raw.index_add_(0, link, val)
        if label == "compressed":
            raw = raw @ torch.as_tensor(readout, device=device, dtype=torch.complex128)
        waves[label] = (
            (raw * phase)
            .reshape(rx, tx, -1)[:, inverse]
            .permute(1, 0, 2, 3)
            .cpu()
            .numpy()
        )
    return waves


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--readout", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--tones", type=int, default=4)
    p.add_argument("--numpy-reference", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new parity receipt")
    torch.set_num_threads(2)
    with np.load(a.packet, allow_pickle=False) as f:
        packet = dict(f.items())
    with np.load(a.readout, allow_pickle=False) as f:
        tone = f[f"tones_{a.tones}"]
        model = f[f"readout_{a.tones}"]
    rows = {str(k): len(packet.get(f"o{k}_link", [])) for k in (2, 3)}
    if not all(rows.values()):
        raise ValueError("New parity must exercise both second and third order")
    base = render(packet, tone, model, "cpu")
    device = torch.device(a.device)
    compare = render(packet, tone, model, device)
    if a.numpy_reference:
        with np.load(a.numpy_reference, allow_pickle=False) as f:
            for k, y in base.items():
                np.testing.assert_allclose(y, f[k], rtol=1e-10, atol=1e-13)
    errors = {}
    for k, y in base.items():
        w = compare[k]
        dy, dw = y[1:] - y[:1], w[1:] - w[:1]
        np.testing.assert_allclose(w, y, rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(dw, dy, rtol=1e-10, atol=1e-13)
        errors[k] = dict(
            max_Spectrum_error=float(np.max(abs(w - y))),
            max_Delta_error=float(np.max(abs(dw - dy))),
        )
    result = dict(
        status="passed",
        module="finite-mode Jones cascade and excess-delay spectral readout",
        device=str(device),
        new_mode_rows=rows,
        output_shape=list(base["dense"].shape),
        errors=errors,
        compared_with_independent_numpy=a.numpy_reference is not None,
        GPU=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    temp = a.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(a.out)


if __name__ == "__main__":
    main()
