"""Compare latent Fourier budgets on an identical prepared validation scene."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pnwo_cst_fit import digest, load_model, open_fold, operator_inputs, read, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    path = args.fit / "frozen.json"
    locked = read(path)
    if (
        digest(args.pack / "validation/manifest.json")
        != locked["development_sha256"]["validation"]
    ):
        raise ValueError("Changed validation scene pack")
    data, _ = open_fold(args.pack, "validation", device)
    current = next(x for x in data if x["event"] == "specular_birth")
    output = args.fit / f"mode-latency-{device.type}.json"
    if output.exists():
        raise FileExistsError(output)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    rows = {}
    with torch.inference_mode():
        for name in ("cst", "cst_modes2"):
            model = load_model(args.fit, locked, name, device)
            x = operator_inputs(current, model.spec)
            for _ in range(6):
                model(x, current["offsets"])
            sync()
            samples = []
            for _ in range(30):
                start = perf_counter()
                model(x, current["offsets"])
                sync()
                samples.append(perf_counter() - start)
            rows[name] = dict(
                modes=model.spec.modes,
                seconds_median=float(np.median(samples)),
                seconds_p95=float(np.percentile(samples, 95)),
                repetitions=len(samples),
            )
    save(
        output,
        dict(
            frozen_sha256=digest(path),
            device=str(device),
            group=current["id"],
            shape=[3, 40, 64, 64],
            warmups=6,
            scope="Model including continuous CSI readout on prepared device tensors",
            variants=rows,
        ),
    )


if __name__ == "__main__":
    main()
