"""Build aperture-matched Full64 modal packets from frozen geometry only."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json, digest
from nwt_production import RUN_ROOT
from pnwo_aperture import anchor
from pnwo_geometry import read_groups
from pnwo_high_order import FirstHit, Mesh
from pnwo_spatial_transport import exact, mode_coverage, packed_methods, transport


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--validation", required=True, type=Path)
    p.add_argument("--ports", required=True, type=Path)
    p.add_argument("--first-hit", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    apertures = {}
    for n in (1, 2, 3, 4):
        with np.load(a.ports / f"ports-{n}.npz", allow_pickle=False) as p:
            apertures[n] = [p[k] for k in ("panels", "selected", "svd", "learned")]
    receipt = {}
    mesh = None
    for split, folder in (("train", a.train), ("validation", a.validation)):
        groups, sha = read_groups(RUN_ROOT, "full64", split, with_channels=False)
        for file in sorted((folder / split).glob("*.npz")):
            cfg, tags, states, _ = groups[file.stem]
            if mesh is None:
                mesh = Mesh(cfg, FirstHit(a.first_hit), "full64")
            with np.load(file, allow_pickle=False) as f:
                packet = {
                    name: f[name]
                    for name in f.files
                    if name != "native" or split == "validation"
                }
            if tags != packet["tags"].tolist():
                raise ValueError("Frozen action order mismatch")
            high, low = exact(packet, (2, 3)), exact(packet, (0, 1))
            phase = (
                anchor(states, packet["carrier"], packet["offsets"])
                if split == "validation"
                else None
            )
            for n, (panels, sampled, svd, ridge) in apertures.items():
                if split == "train" and n == 4:
                    continue
                started = perf_counter()
                modal = transport(
                    cfg,
                    states,
                    packet,
                    panels,
                    sampled,
                    full_packet=True,
                    neighbors=1,
                    mesh=mesh,
                )
                cap_time = perf_counter() - started
                variants = {}
                if split == "validation":
                    local = transport(
                        cfg, states, packet, panels, sampled, full_packet=True
                    )
                    variants["native"] = packet["native"]
                    from pnwo_spatial_transport import render

                    variants["local"] = render(local)
                    variants.update(
                        packed_methods(high, phase, panels, sampled, svd, ridge)
                    )
                if n == 4:
                    np.testing.assert_array_equal(modal["base"], high)
                output = a.out / f"{split}-{file.stem}-p{n}.npz"
                np.savez(
                    output, **modal, tags=np.array(tags), high=high, low=low, **variants
                )
                row = dict(
                    ports=n,
                    rows=len(modal["row"]),
                    map_sha256=sha,
                    source_sha256=digest(file),
                    transport_s=cap_time,
                    borrowed_rows=int(modal["borrowed"].sum()),
                    cross=mode_coverage(packet, modal["modes"], sampled),
                )
                if split == "validation":
                    row["local"] = mode_coverage(packet, local["modes"], sampled)
                receipt[output.name] = row
                print(output.name, row, flush=True)
    atomic_json(a.out / "pack.json", receipt)


if __name__ == "__main__":
    main()
