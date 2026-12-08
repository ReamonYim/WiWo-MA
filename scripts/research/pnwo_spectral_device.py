"""Time the new spectral baselines with explicit device residency and memory."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def elapsed(method, device):
    output = method()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    durations = []
    for _ in range(5):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            output = method()
            end.record()
            end.synchronize()
            durations.append(start.elapsed_time(end) * 0.001)
        else:
            t = perf_counter()
            output = method()
            durations.append(perf_counter() - t)
    memory = (
        dict(
            peak_allocated=torch.cuda.max_memory_allocated(device),
            peak_reserved=torch.cuda.max_memory_reserved(device),
        )
        if device.type == "cuda"
        else None
    )
    return output, float(np.median(durations)), memory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new output path")
    torch.set_num_threads(2)
    device = torch.device(a.device)
    with np.load(a.pack, allow_pickle=False) as data:
        p = {name: torch.as_tensor(data[name], device=device) for name in data.files}
    rx, tx = p["dimensions"].tolist()
    n = rx * tx
    channel_count = len(p["frequency"])
    complex_type = torch.complex128

    def raw(freq):
        result = torch.zeros((n, len(freq)), dtype=complex_type, device=device)
        values = p["amplitude"][:, None] * torch.exp(
            -2j * np.pi * p["delay"][:, None] * freq[None, :]
        )
        return result.index_add_(0, p["link"], values)

    def recurrence():
        freq = p["frequency"]
        start = p["amplitude"] * torch.exp(-2j * np.pi * p["delay"] * freq[0])
        increment = torch.exp(-2j * np.pi * p["delay"] * (freq[1] - freq[0]))[:, None]
        twiddle = torch.cumprod(increment.expand(-1, channel_count - 1), dim=1)
        samples = torch.cat((start[:, None], start[:, None] * twiddle), dim=1)
        bins = torch.zeros((n, channel_count), dtype=complex_type, device=device)
        return bins.index_add_(0, p["link"], samples)

    def fft_grid():
        size = 256
        freq = p["frequency"]
        angles = (freq[1] - freq[0]) * p["delay"]
        cell = torch.round(size * angles).long()
        residue = -2j * np.pi * (angles - cell / size)
        v = p["amplitude"] * torch.exp(-2j * np.pi * freq[0] * p["delay"])
        slot = p["link"] * size + torch.remainder(cell, size)
        index = torch.arange(channel_count, device=device)
        bins = torch.zeros((n, channel_count), dtype=complex_type, device=device)
        for j in range(5):
            grid = torch.zeros(n * size, dtype=complex_type, device=device).index_add_(
                0, slot, v
            )
            bins += torch.fft.fft(grid.reshape(n, size), dim=-1)[:, :channel_count] * (
                index**j
            )
            v = v * residue / (j + 1)
        return bins

    def readout(response):
        array = (response * p["phase"]).reshape(rx, tx, -1)
        return array[:, p["inverse"]].permute(1, 0, 2, 3).contiguous()

    opts = {
        "vectorized_CIR_CFR": lambda: raw(p["frequency"]),
        "phase_recurrence": recurrence,
        "gridded_fft256_degree4": fft_grid,
    }
    for n_sp in (2, 4, 8, 16):
        for label in ("poly", "fixed", "svd", "learned"):
            dims = p[f"tones_{n_sp}"]
            w = p[f"{label}_{n_sp}"].to(complex_type)
            opts[f"{label}_{n_sp}"] = lambda dims=dims, w=w: (
                raw(p["frequency"][dims]) @ w
            )

    stats = {}
    truth = p["target"]
    axes = (1, 2, 3)
    norm = (truth.abs() ** 2).sum(dim=axes)
    target_delta = truth[1:] - truth[:1]
    target_delta_power = (target_delta.abs() ** 2).sum(dim=axes)
    phase_mask = truth.abs() > truth.abs().amax(dim=axes, keepdim=True) * 1e-3
    for label, method in opts.items():
        y, seconds, memory = elapsed(lambda: readout(method()), device)
        diff = (y[1:] - y[:1]) - target_delta
        if label in ("vectorized_CIR_CFR", "phase_recurrence"):
            torch.testing.assert_close(y, truth, rtol=1e-10, atol=1e-13)
        stats[label] = dict(
            s=seconds,
            memory=memory,
            complex_CSI_NMSE_median=float(
                torch.quantile(
                    ((y - truth).abs() ** 2).sum(dim=axes) / norm.clamp_min(1e-30), 0.5
                )
            ),
            delta_NMSE_median=float(
                torch.quantile(
                    (diff.abs() ** 2).sum(dim=axes)
                    / target_delta_power.clamp_min(1e-30),
                    0.5,
                )
            ),
            phase_abs_p95_rad=float(
                torch.quantile(
                    torch.angle(y[phase_mask] * truth[phase_mask].conj()).abs(), 0.95
                )
            ),
        )
    result = dict(
        device=a.device,
        GPU=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        stage="resident spectral synthesis, learned mapping and shared-output gather",
        timing=stats,
    )
    r = a.out.with_suffix(".tmp")
    r.write_text(json.dumps(result, indent=2) + "\n")
    r.replace(a.out)


if __name__ == "__main__":
    main()
