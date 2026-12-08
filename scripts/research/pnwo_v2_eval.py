"""Compare learned scatter, geometry-only references, and material-angle resolution."""

import argparse
from pathlib import Path

import numpy as np

from nwt_accel_pipeline import atomic_json
from pnwo_evaluate import aggregate, score
from pnwo_v2_geometry import physical
from wiwo_ma.neural_sim.wave import slab


def angular_fields(packet, bins):
    modified = packet.copy()
    for order in range(1, 4):
        prefix = f"o{order}_"
        if prefix + "features" not in packet:
            continue
        feat = packet[prefix + "features"]
        # Quantize incidence angle only, leaving exact direction, length,
        # antenna projections and coherent absolute-frequency phase intact.
        spacing = np.pi / 2 / bins
        rounded = np.round(np.arccos(np.clip(feat[..., 4], 0, 1)) / spacing) * spacing
        gamma = np.stack(
            slab(
                np.cos(rounded),
                np.expm1(feat[..., 0]),
                np.expm1(feat[..., 1]),
                feat[..., 2],
                packet["carrier"],
            ),
            axis=-1,
        )
        modified[prefix + "reflection"] = gamma * np.sqrt(
            np.maximum(0, 1 - feat[..., 3:4] ** 2)
        )
    return sum(physical(modified).values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=Path, required=True)
    p.add_argument("--trained", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new artifact")
    result = {}
    for path in sorted((a.physical / "validation").glob("*-targets.npz")):
        name = path.name.removesuffix("-targets.npz")
        parent = path.parent
        with np.load(path, allow_pickle=False) as f:
            tags = f["tags"].tolist()
            native = f["native"]
            levels = {k: f[k] for k in f.files if k.isdigit()}
        fine = levels[max(levels, key=int)]
        with np.load(parent / f"{name}-coarse.npz", allow_pickle=False) as f:
            packet = dict(f.items())
        coarse = sum(physical(packet).values())
        cases = {"coarse": coarse, "fine": fine}
        signed = sum(physical(packet, paired=True).values())
        reference = coarse[1:] - coarse[:1]
        np.testing.assert_allclose(signed, reference, rtol=1e-10, atol=2e-13)
        checks = {
            "direct_delta_signed_readout_max_abs": float(
                np.max(abs(signed - reference))
            )
        }
        if a.trained:
            with np.load(a.trained / f"{name}.npz", allow_pickle=False) as f:
                cases.update(
                    distilled=f["distilled"], learned_native=f["learned_native"]
                )
                np.testing.assert_array_equal(native, f["native"])
                np.testing.assert_array_equal(fine, f["teacher"])
                np.testing.assert_allclose(coarse, f["coarse"], atol=2e-13, rtol=1e-10)
                checks["CPU_numpy_torch_CSI_max_abs"] = float(
                    abs(coarse - f["coarse"]).max()
                )
        cases.update(
            {f"incidence_bins_{n}": angular_fields(packet, n) for n in (4, 16, 64)}
        )
        result[name] = dict(
            native=score(tags, native, cases, 7.32e-15),
            fine_teacher=score(tags, fine, cases, 7.32e-15),
            checks=checks,
        )
    atomic_json(
        a.out,
        dict(
            groups=result,
            native=aggregate({k: v["native"] for k, v in result.items()}),
            fine_teacher=aggregate({k: v["fine_teacher"] for k, v in result.items()}),
        ),
    )


if __name__ == "__main__":
    main()
