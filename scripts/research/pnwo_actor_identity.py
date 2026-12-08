"""Compare the coherent Actor field on two archived Full64 cost poses."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json
from nwt_native_support import ACTOR_PREFIX, SpecularFaces, file_tables
from nwt_production import BASE
from pnwo_certified_field import compare_geometry
from pnwo_high_order import FirstHit, Mesh, prepare
from pnwo_identity_study import C, field, keyed_rows, reconstruct
from pnwo_v2_geometry import physical
from wiwo_ma.platform.config import frequency_offsets


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-hit-library", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new audit output")
    root = BASE / "production-01/cost-gpu-0/full64"
    names = ("moving", "moving_with_joint_action")
    start = perf_counter()
    cfg = json.loads(
        (root / names[0] / "complete_paths/native-config.json").read_text()
    )
    mesh = Mesh(cfg, FirstHit(args.first_hit_library), "full64")
    catalog = SpecularFaces(cfg, BASE / "town-assets")
    report = {}
    for name in names:
        pose = root / name
        complete = pose / "complete_paths"
        cfg = json.loads((complete / "native-config.json").read_text())
        state = json.loads((pose / "physical-state.json").read_text())
        offsets = frequency_offsets(cfg)
        rows = keyed_rows(file_tables(complete))
        solved = reconstruct(sorted(rows), state, cfg, catalog, mesh, offsets)
        with np.load(complete / "channel.npz", allow_pickle=False) as f:
            native = f["H"]
            np.testing.assert_array_equal(offsets, f["frequency_offsets_hz"])
        packet, cost = prepare(mesh, cfg, [state], 2048, 5.0, actor_aims=192)
        packet.update(tags=np.array(["control"]), native=native[None])
        certified, _ = compare_geometry(packet, 0, native, rows, solved)
        actors = {
            k: v
            for k, v in rows.items()
            if any(s[0].startswith(ACTOR_PREFIX) for s in k[1])
        }
        actor_raw = np.zeros_like(native, dtype=complex)
        actor_supported = np.zeros_like(actor_raw)
        classes = {}
        for (link, surfaces), branch in actors.items():
            kind = (
                "actor_only"
                if all(s[0].startswith(ACTOR_PREFIX) for s in surfaces)
                else "mixed"
            )
            label = f"order{len(surfaces)}_{kind}"
            component = classes.setdefault(label, np.zeros_like(actor_raw))
            spectrum = sum(field(row[2], row[1], offsets) for row in branch)
            component[link] += spectrum
            actor_raw[link] += spectrum
            proof = solved.get((link, surfaces))
            if proof is not None:
                actor_supported[link] += field(
                    proof["coeff"], proof["length"] / C, offsets
                )
        waves = physical(packet, classes=True)
        actor_geometry = sum(waves[f"vehicle_{order}"][0] for order in (1, 2, 3))[
            :, None
        ]
        power = float(np.vdot(native, native).real)
        actor_power = float(np.vdot(actor_raw, actor_raw).real)
        support_error = actor_supported - actor_raw
        report[name] = dict(
            native_actor_rows=sum(map(len, actors.values())),
            native_actor_identities=len(actors),
            independently_visible_native_actor_identities=len(
                actors.keys() & solved.keys()
            ),
            native_actor_energy=actor_power / power,
            native_support_actor_NMSE=float(np.vdot(support_error, support_error).real)
            / max(actor_power, 1e-30),
            emitted_actor_energy=float(np.vdot(actor_geometry, actor_geometry).real)
            / power,
            signed_interference_emitted_minus_native_actor=float(
                -2 * np.vdot(actor_geometry, actor_raw).real
            )
            / power,
            native_by_order_actor_or_mixed_energy={
                k: float(np.vdot(v, v).real) / power for k, v in classes.items()
            },
            geometry_s=cost["geometry_s"],
            certified=certified,
        )
        print(name, report[name]["native_actor_rows"], flush=True)
    atomic_json(
        args.out,
        dict(
            scope="Two archived Full64 cost poses with native support used only for diagnostics",
            elapsed_s=perf_counter() - start,
            states=report,
        ),
    )


if __name__ == "__main__":
    main()
