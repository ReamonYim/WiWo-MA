"""Measure actual legal environments and sparse-port high-order geometry preparation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json
from nwt_production import RUN_ROOT
import pnwo_v2_mechanics as control
from pnwo_aperture import anchor, decode
from pnwo_geometry import legal_context, read_groups
from pnwo_high_order import FirstHit, Mesh, compile_first_hit, prepare
from pnwo_spectral_baselines import Spectrum, quality
from wiwo_ma.platform.storage import plain


def exact(packet):
    buffer = Spectrum(
        dict(**packet, tags=np.array([], dtype="U1"), native=None), (0, 1, 2, 3), 1.0
    )
    return buffer.output(buffer.recurrence())


def subset(states, ports):
    sliced = []
    for view in states:
        copy = dict(view)
        for key in ("tx_port_positions", "tx_port_orientations_rad"):
            copy[key] = np.asarray(view[key])[ports.ravel()].tolist()
        sliced.append(copy)
    return sliced


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rays", type=int, default=2048)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    groups, _ = read_groups(RUN_ROOT, "full64", "validation", with_channels=False)
    name, (cfg, _, states, _) = next(iter(groups.items()))
    so = a.out / "first-hit.so"
    compile_first_hit(so)
    start = perf_counter()
    mesh = Mesh(cfg, FirstHit(so), "full64")
    t_build = perf_counter() - start
    world, tick = legal_context("full64", name, cfg)
    start = perf_counter()
    world.advance_to(max(0.0, (tick - 40) // 10 / 10))
    shared_s = perf_counter() - start
    control._WORLD, control._STOP, control._SNAPSHOT = (
        world,
        tick / 100.0,
        world.snapshot(),
    )
    actions = control.actions(cfg, 128)
    sanity = [plain(control.execute(target)[0]) for target in actions[:2]]

    def prep(rows, orders=(0, 1, 2, 3)):
        return prepare(mesh, cfg, rows, a.rays, 5.0, orders=orders)

    packet, cold = prep(states)
    cross = {}
    for n in (2, 3):
        with np.load(a.weights / f"ports-{n}.npz") as f:
            ports, panels, readout = f["selected"], f["panels"], f["learned"]
        t = perf_counter()
        dense, full_receipt = prep(states, (2, 3))
        dense_out = exact(dense)
        dense_wall = perf_counter() - t
        t = perf_counter()
        restricted, receipt = prep(subset(states, ports), (2, 3))
        sparse = exact(restricted)
        np.testing.assert_allclose(
            sparse, dense_out[:, :, ports.ravel()], atol=2e-14, rtol=1e-9
        )
        result = decode(
            sparse,
            anchor(states, packet["carrier"], packet["offsets"]),
            panels,
            ports,
            readout,
        )
        cross[str(n)] = dict(
            full_block_s=dense_wall,
            sparse_block_s=perf_counter() - t,
            modeled_ports=int(ports.size),
            exact_selected_aperture_match=True,
            quality=quality(result, dense_out),
            full_geometry_s=full_receipt["geometry_s"],
            sparse_geometry_s=receipt["geometry_s"],
        )
    # Relocate only the Actor by its archived instantaneous velocity over 0.25 s.
    # This is a counterfactual local environmental update, holding TX/RX fixed.
    shifted = [deepcopy(states[0])]
    sample = shifted[0]["actors"][0]
    sample["position_m"] = (
        np.asarray(sample["position_m"]) + 0.25 * np.asarray(sample["velocity_m_s"])
    ).tolist()
    _, changed = prep(shifted)
    if changed["shared_discovery_reused"]:
        raise RuntimeError("Actor motion did not invalidate discovery")
    _, restored = prep(states[:1])
    if restored["shared_discovery_reused"]:
        raise RuntimeError("Actor cache reused for a different pose")
    rows = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("fork")) as pool:
        for n in (1, 8, 32, 128):
            t = perf_counter()
            q = list(pool.map(control.execute, actions[:n], chunksize=1))
            mechanics = perf_counter() - t
            for expected, (actual, _) in zip(sanity, q):
                if expected != plain(actual):
                    raise ValueError(
                        "Parallel mechanics disagrees with the serial state"
                    )
            current = [state for state, _ in q]
            waves, timing = prep(current)
            wave = perf_counter()
            response = exact(waves)
            wave_s = perf_counter() - wave
            wall = perf_counter() - t
            if not np.isfinite(response).all() or response.shape != (n, 40, 64, 64):
                raise AssertionError("Invalid exact high-order channel")
            rows[str(n)] = dict(
                total_s=wall,
                mechanics_s=mechanics,
                discovery_s=timing["discovery_s"],
                geometry_s=timing["geometry_s"],
                wave_s=wave_s,
                response_bytes=response.nbytes,
                cache_hit=timing["shared_discovery_reused"],
            )
            del response, waves
            print("legal-actions", n, rows[str(n)], flush=True)
    atomic_json(
        a.out / "result.json",
        dict(
            rays=a.rays,
            cold_frozen_geometry=cold,
            moved_actor_geometry=changed,
            original_actor_restored=restored,
            offline_mesh_s=t_build,
            shared_mechanics_prefix_s=shared_s,
            sparse_high_order=cross,
            new_actions=rows,
            parallel_workers=4,
        ),
    )


if __name__ == "__main__":
    main()
