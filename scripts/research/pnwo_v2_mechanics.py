"""Share a mechanical prefix across independent CPU workers without changing any tick."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json, event
from nwt_production import RUN_ROOT
from pnwo_geometry import legal_context, read_groups
from pnwo_v2_geometry import Atlas, pack_group, physical
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.storage import plain


_WORLD = None
_SNAPSHOT = None
_STOP = None


def execute(action):
    started = perf_counter()
    _WORLD.restore(_SNAPSHOT)
    _WORLD.submit_many(action)
    state = _WORLD.advance_to(_STOP)
    if not all(m["completed"] for m in state["mechanics"]):
        raise ValueError("Mechanical state did not settle")
    return state, perf_counter() - started


def actions(cfg, count):
    bs = cfg["base_stations"][0]
    results = []
    for i in range(count):
        r = (i + 1) / 129.0
        panel = bs["panels"][0]["id"]
        targets = [
            constrained_target(
                cfg, bs["id"], panel, [r * 0.001, 0, 0], [0, 0, r * 0.0005]
            )
        ]
        if i % 2 == 1:
            targets.append(
                constrained_target(
                    cfg,
                    bs["id"],
                    bs["panels"][1]["id"],
                    [-r * 0.001, 0, 0],
                    [0, 0, -r * 0.0005],
                )
            )
        results.append(targets)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 8, 32, 128])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--patches", type=int, default=16)
    a = parser.parse_args()
    if (
        a.out.exists()
        or max(a.counts) > 128
        or min(a.threads, *a.counts, a.patches) < 1
    ):
        parser.error("Choose a fresh output and valid action sizes")
    train, _ = read_groups(RUN_ROOT, "full64", "train", with_channels=False)
    val, _ = read_groups(RUN_ROOT, "full64", "validation", with_channels=False)
    name, row = next(iter(val.items()))
    cfg = row[0]
    global _WORLD, _SNAPSHOT, _STOP
    _WORLD, tick = legal_context("full64", name, cfg)
    _STOP = tick / 100.0
    start = perf_counter()
    _WORLD.advance_to(max(0.0, (tick - 40) // 10 / 10))
    _SNAPSHOT = _WORLD.snapshot()
    prefix = perf_counter() - start
    shifts = actions(cfg, max(a.counts))
    start = perf_counter()
    serial = [execute(x) for x in shifts[: min(16, len(shifts))]]
    serial_s = perf_counter() - start
    atlas = Atlas(cfg, [v[2][0] for v in train.values()], a.patches, "full64")
    rows = {}
    with ProcessPoolExecutor(
        max_workers=a.threads, mp_context=get_context("fork")
    ) as pool:
        for count in a.counts:
            t = perf_counter()
            raw = list(pool.map(execute, shifts[:count], chunksize=1))
            mechanics = perf_counter() - t
            for synchronous, parallel in zip(serial, raw):
                if plain(synchronous[0]) != plain(parallel[0]):
                    raise ValueError("Parallel mechanical state mismatch")
            states = [x[0] for x in raw]
            if (
                len({np.asarray(s["tx_port_positions"]).tobytes() for s in states})
                != count
            ):
                raise ValueError("Mechanical branches are not distinct")
            g = perf_counter()
            pack, timing = pack_group(atlas, states, a.patches)
            geometry = perf_counter() - g
            w = perf_counter()
            predicted = sum(physical(pack).values())
            wave = perf_counter() - w
            if not np.isfinite(predicted).all() or len(predicted) != count:
                raise ValueError("Invalid batch field")
            elapsed = perf_counter() - t
            event(
                "pnwo_v2_parallel",
                count=count,
                elapsed_s=elapsed,
                geometry_s=geometry,
                mechanics_s=mechanics,
            )
            rows[str(count)] = dict(
                warm_env_wall_s=elapsed,
                actions_per_s=count / elapsed,
                mechanics_s=mechanics,
                geometry_s=geometry,
                physical_wave_s=wave,
                unique_tx=timing["unique_TX"],
                endpoints_exact_for=min(len(serial), count),
                CSI_bytes=predicted.nbytes,
            )
    atomic_json(
        a.out,
        dict(
            batches=rows,
            shared_prefix_s=prefix,
            offline_atlas_s=atlas.build_s,
            original_serial_profile=dict(count=len(serial), wall_s=serial_s),
            parallel_workers=a.threads,
            patches=a.patches,
            method="original full ticks via process-local snapshot",
        ),
    )


if __name__ == "__main__":
    main()
