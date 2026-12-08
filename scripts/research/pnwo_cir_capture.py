"""Freeze a new route-disjoint CIR pilot and trace only declared physical sources."""

from argparse import ArgumentParser
from copy import deepcopy
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_cost_probe import solve
from nwt_group_store import sha_file
from pnwo_anchor_mechanics import AnchorWorld
from pnwo_dynamic_corpus import (
    ASSETS,
    DEFAULT_ROOT,
    LEAD_TICKS,
    DynamicScenes,
    EventGeometry,
    route_file,
)
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import ROOT, fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target

STUDY = DEFAULT_ROOT.parent / "cir-continuous-operator-v3"
PANELS = (1, 6, 10, 15)
ARM_NAMES = ("control", "half_mm", "rotation", "joint")
ROUTES = (
    ("development", "Straight 1", "ThreeCar", "car2.csv"),
    ("development", "Corner 2", "ThreeCar", "car2.csv"),
    ("development", "Straight 2", "ThreeCar", "car2.csv"),
    ("validation", "Straight 3", "ThreeCar", "car1.csv"),
    ("blind", "Corner 1", "ThreeCar", "car3.csv"),
    ("blind", "Corner 3", "FourCar", "car2.csv"),
)
LOCAL = {1: (0,), 2: (0, 3), 4: (0, 1, 2, 3)}
PILOT = (
    ("v3-00", "pre_entry"),
    ("v3-00", "deep_block"),
    ("v3-00", "recovered"),
    ("v3-01", "specular_birth"),
)


def read(path):
    return json.loads(path.read_text())


def ports(n):
    return np.array([p * 4 + i for p in range(16) for i in LOCAL[n]])


def compact(cfg, state, n):
    """Reindex SDK axes without synthesizing or moving any selected antennas."""
    native = deepcopy(cfg)
    native["actors"] = []
    native["rt"]["max_display_paths"] = 0
    if n != 4:
        for panel in native["base_stations"][0]["panels"]:
            panel["array"].update(rows=1, cols=n)
    native = validate(native)
    index = ports(n)
    subset = dict(state, configuration_sha256=fingerprint(native))
    for k in ("tx_port_positions", "tx_port_orientations_rad", "tx_port_map"):
        subset[k] = np.asarray(state[k])[index].copy()
    subset["tx_port_map"][:, 2] = np.tile(np.arange(n), 16)
    return native, subset, index


def state_group(scenes, item):
    config = scenes.configuration(item)
    world = AnchorWorld(config, scenes.vehicle)
    world.advance_to((item["tick"] - LEAD_TICKS) / 100)
    start = world.snapshot()
    bs = config["base_stations"][0]
    states = {}
    for arm, dx, yaw, panels in (
        ("control", 0, 0, ()),
        ("half_mm", 0.0005, 0, PANELS[:1]),
        ("rotation", 0, 0.45, PANELS[1:2]),
        ("joint", 0.009, 0.8, PANELS),
    ):
        world.restore(start)
        cmds = [
            constrained_target(
                config,
                bs["id"],
                bs["panels"][i]["id"],
                [dx * (-1) ** j, 0, 0],
                [0, 0, np.deg2rad(yaw) * (-1) ** j],
            )
            for j, i in enumerate(panels)
        ]
        if cmds:
            world.submit_many(cmds)
        state = world.advance_to(item["tick"] / 100)
        if not all(p["completed"] for p in state["mechanics"]):
            raise ValueError(f"{item['id']} {arm} did not settle")
        if arm != "control":
            control = states["control"][0]
            for key in ("rx_port_positions", "rx_port_orientations_rad", "rx_port_map"):
                np.testing.assert_array_equal(state[key], control[key])
            np.testing.assert_array_equal(
                state["actors"][0]["vertices"], control["actors"][0]["vertices"]
            )
            assert state["timestamp"] == control["timestamp"]
            assert not (
                np.array_equal(state["tx_port_positions"], control["tx_port_positions"])
                and np.array_equal(
                    state["tx_port_orientations_rad"],
                    control["tx_port_orientations_rad"],
                )
            )
        states[arm] = state, cmds
    return config, states


def freeze(path):
    if path.exists():
        raise FileExistsError(path)
    scenes = DynamicScenes(ASSETS, "full64")
    geom = EventGeometry(scenes)
    groups = []
    history = read(DEFAULT_ROOT / "plan.json")
    old_sha = {t["item"]["route_sha256"] for t in history["tasks"]}
    for i, (fold, family, folder, member) in enumerate(ROUTES):
        track = route_file(folder, family, member)
        route_id = f"v3-{i:02d}"
        digest = sha_file(track)
        if digest in old_sha:
            raise ValueError("Pilot route already appears in historical data")
        old_sha.add(digest)
        witness = geom.witness(
            scenes.track(str(track.relative_to(ROOT)), digest), i + 8
        )
        for tick, event, blocked, reflected in witness.pop("events"):
            if event == "clear":
                continue
            group = dict(
                id=f"{route_id}-{event}",
                split=fold,
                route_family=family,
                route_id=route_id,
                route=str(track.relative_to(ROOT)),
                route_sha256=digest,
                event=event,
                tick=tick,
                witness=witness,
                blocked=blocked,
                reflected=reflected,
            )
            # Time, action and collision checks run for all prospectively frozen groups.
            cfg, states = state_group(scenes, group)
            group["physical_fingerprint"] = fingerprint(cfg)
            assert len(states["control"][0]["tx_port_positions"]) == 64
            groups.append(group)
        print("frozen", route_id, fold, flush=True)
    assert len(groups) == 30 and len(PILOT) == 4
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        path,
        dict(
            schema="pnwo-cir-v3-30",
            groups=groups,
            arms=list(ARM_NAMES),
            pilot=[list(x) for x in PILOT],
            original_sha256=sha_file(DEFAULT_ROOT / "plan.json"),
            blind="No RT output or channel labels to be generated in the pilot for blind routes.",
        ),
    )


def capture(plan_path, lane, out):
    group = [
        g
        for g in read(plan_path)["groups"]
        if (g["route_id"], g["event"]) == PILOT[lane]
    ][0]
    if group["split"] != "development":
        raise ValueError("Blind and validation data are sealed for this pilot")
    out.mkdir(parents=True, exist_ok=False)
    runtime = audit_host()
    initialize_cuda(runtime)
    scenes = DynamicScenes(ASSETS, "full64")
    cfg, states = state_group(scenes, group)
    if fingerprint(cfg) != group["physical_fingerprint"]:
        raise ValueError("Frozen geometry changed")
    before = perf_counter()
    engine = None

    def check():
        if perf_counter() - before > 1200:
            raise TimeoutError("CIR pilot lane wall-clock budget")
        if (
            engine is not None
            and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)
            > 24 * 2**30
        ):
            raise RuntimeError("CIR pilot exceeded CUDA allocator budget")

    materials = part_materials(read(ASSETS / "vehicle-receipt.json"), 2.8e9, "nominal")
    base_cfg, _, _ = compact(cfg, states["control"][0], 4)
    engine = NativeRT(base_cfg, check_budget=check)
    install_actor(engine, scenes.vehicle, materials)
    timings = {}
    receipt = dict(
        plan_sha256=sha_file(plan_path),
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        group=group,
        initialization_s=perf_counter() - before,
        captures=timings,
        native_source_sha256=sha_file(
            Path(__import__(NativeRT.__module__, fromlist=["x"]).__file__)
        ),
    )
    # First trace is separated. Rotate the measured 1/2/4 port order across lanes.
    sequence = [
        ("warmup", 1),
        *[("control", n) for n in np.roll([1, 2, 4], lane)],
        *((arm, 4) for arm in ARM_NAMES[1:]),
    ]
    try:
        for name, n in sequence:
            arm = "control" if name == "warmup" else name
            n = int(n)
            state, commands = states[arm]
            native, subset, index = compact(cfg, state, n)
            engine.config = native
            source = expand_parts(subset, scenes.vehicle, engine.actors)
            key = f"{name}-{n}"
            target = out / key
            data, H = solve(engine, source, native, target, name != "warmup", check)
            assert H.shape == (40, 1, len(index), 64)
            write_json(
                target / "aperture.json",
                dict(
                    original_port_indices=index,
                    actions=commands,
                    logical_layout=[16, 64, 40, 64],
                    physically_traced_tx=len(index),
                ),
            )
            if name != "warmup":
                for f in target.glob("paths-*.npz"):
                    with np.load(f, allow_pickle=False) as table:
                        tx = table["tx_port"]
                        np.testing.assert_array_equal(
                            table["source_positions"],
                            np.asarray(state["tx_port_positions"])[index[tx]],
                        )
            timings[key] = data
            write_json(out / "run.json", receipt)
            if arm not in [k for k in ("warmup",)]:
                write_json(out / f"physical-{arm}.json", state)
            print(key, round(data["solve_wall_s"], 3), flush=True)
    finally:
        engine.close()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "capture"))
    p.add_argument("--plan", type=Path, default=STUDY / "plan.json")
    p.add_argument("--lane", type=int, choices=range(4))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.plan)
    else:
        capture(a.plan, a.lane, a.out)


if __name__ == "__main__":
    main()
