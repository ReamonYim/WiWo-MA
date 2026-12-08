"""Parallel, route-cached counterfactuals using the original mechanical actuators."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from pnwo_anchor_live import execute
from pnwo_anchor_mechanics import AnchorWorld
from pnwo_cir_capture import STUDY
from pnwo_dynamic_corpus import (
    ASSETS,
    DEFAULT_ROOT,
    LEAD_TICKS,
    DynamicScenes,
    schedule,
)
from wiwo_ma.mechanics import MechanicalController, euler_to_matrix
from wiwo_ma.neural_sim_v2.town import ACTOR, TownWorld
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.physics import constrained_target, pose_at
from wiwo_ma.platform.storage import encode


class QuietController(MechanicalController):
    def advance(self, dt, timestamp_end=None):
        if (
            dt >= 0
            and timestamp_end is not None
            and timestamp_end >= self.state.time
            and abs(timestamp_end - self.state.time - dt) <= 1e-8
            and not self.pending
            and self.velocity_command is None
            and self.translation is None
            and self.state.completed
        ):
            self.state.time = timestamp_end
            self._update_status()
            return self.state
        return super().advance(dt, timestamp_end)


class SharedWorld(AnchorWorld):
    def __init__(self, cfg, vehicle):
        self.exogenous = {}
        super().__init__(cfg, vehicle)
        for ctrl in self.controllers:
            ctrl.__class__ = QuietController

    def state(self):
        if not getattr(self, "_inside_tick", False):
            return super().state()
        if self.tick not in self.exogenous:
            bs = [pose_at(b, self.time) for b in self.config["base_stations"]]
            actors = []
            for a in self.config["actors"]:
                if a["id"] == ACTOR:
                    point, yaw, _, _ = self.vehicle.track.pose(self.time)
                    rotation = euler_to_matrix(yaw)
                else:
                    point, rotation, _, _ = pose_at(a, self.time)
                actors.append(
                    dict(position_m=point, rotation_matrix=rotation, size_m=a["size_m"])
                )
            self.exogenous[self.tick] = bs, actors
        bs, actors = self.exogenous[self.tick]
        positions = []
        rotations = []
        velocities = []
        for (i, _), controller in zip(self.panels, self.controllers, strict=True):
            p, r, v, w = bs[i]
            s = controller.state
            offset = r @ s.position
            positions.append(p + offset)
            rotations.append(r @ s.rotation)
            # Cross product has the same component order as np.cross.
            cross = np.array(
                [
                    w[1] * offset[2] - w[2] * offset[1],
                    w[2] * offset[0] - w[0] * offset[2],
                    w[0] * offset[1] - w[1] * offset[0],
                ]
            )
            velocities.append(v + r @ s.velocity + cross)
        return dict(
            positions=np.asarray(positions),
            rotations=np.asarray(rotations),
            velocities=np.asarray(velocities),
            actors=actors,
        )


def init_worker(cfg, vehicle, snap, tick):
    global WORLD, SNAPSHOT, TICK
    WORLD = SharedWorld(cfg, vehicle)
    SNAPSHOT = snap
    TICK = tick


def move(command):
    return execute(WORLD, SNAPSHOT, command, TICK)


def bank(cfg):
    base = cfg["base_stations"][0]
    return [
        [
            constrained_target(
                cfg,
                base["id"],
                base["panels"][k]["id"],
                [(-1) ** j * 0.001 * (i + 1) / 129, 0, 0],
                [0, 0, (-1) ** j * 0.0005 * (i + 1) / 129],
            )
            for j, k in enumerate((1, 6) if i % 2 else (10, 15))
        ]
        for i in range(128)
    ]


def bench(out, workers, original_check=True):
    tasks = schedule(DEFAULT_ROOT / "plan.json")["tasks"]
    row = next(
        t["item"]
        for t in tasks
        if t["item"]["route_id"] == "route-04" and t["item"]["event"] == "pre_entry"
    )
    scene = DynamicScenes(ASSETS, "full64")
    cfg = scene.configuration(row)
    tick = row["tick"]
    actions = bank(cfg)
    original = TownWorld(cfg, scene.vehicle)
    baseline = AnchorWorld(cfg, scene.vehicle)
    single = SharedWorld(cfg, scene.vehicle)
    for world in (original, baseline, single):
        world.advance_to((tick - LEAD_TICKS) / 100)
    snap = baseline.snapshot()
    assert encode(snap) == encode(original.snapshot()) == encode(single.snapshot())
    measurements = {}
    results = {}
    for method, world in (("serial_v2", baseline), ("cached_serial", single)):
        begin = perf_counter()
        states = []
        for i, cmd in enumerate(actions, 1):
            states.append(execute(world, snap, cmd, tick))
            if i in (1, 8, 32, 128):
                measurements.setdefault(str(i), {})[method] = perf_counter() - begin
        results[method] = states
        print(method, measurements["128"][method], flush=True)
    t = perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("fork"),
        initializer=init_worker,
        initargs=(cfg, scene.vehicle, snap, tick),
    ) as pool:
        pool.submit(move, actions[0]).result()
        start_s = perf_counter() - t
        for n in (1, 8, 32, 128):
            begin = perf_counter()
            parallel = list(pool.map(move, actions[:n], chunksize=1))
            measurements[str(n)]["parallel_cached"] = perf_counter() - begin
            for i, val in enumerate(parallel):
                assert (
                    encode(val)
                    == encode(results["serial_v2"][i])
                    == encode(results["cached_serial"][i])
                )
            print("parallel", n, measurements[str(n)]["parallel_cached"], flush=True)
    if original_check:
        for i, action in enumerate(actions):
            assert encode(execute(original, snap, action, tick)) == encode(
                results["serial_v2"][i]
            )
    for world in (original, baseline, single):
        world.restore(snap)
        command = [dict(actions[0][0], position_m=[1e6, 0, 0])]
        try:
            world.submit_many(command)
        except ValueError:
            assert encode(world.snapshot()) == encode(snap)
        else:
            raise AssertionError("Out-of-workspace command was accepted")
    write_json(
        out,
        dict(
            counts=measurements,
            setup_s=start_s,
            workers=workers,
            full_endpoint_parity_with_original=128 if original_check else 0,
            original_workspace_rollback_verified=True,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=STUDY / "mechanics.json")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--timing-only", action="store_true")
    a = p.parse_args()
    assert not a.out.exists() and a.workers > 0
    bench(a.out, a.workers, original_check=not a.timing_only)
