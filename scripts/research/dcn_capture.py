"""Collect scene-matched Full64 geometry probes under the admitted RT protocol."""

import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_cost_probe import solve
from nwt_native_results import admitted_run
from pnwo_cir_capture import STUDY, compact
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, DynamicScenes
from wiwo_ma.neural_sim_v3.native import audit_host, digest, initialize_cuda, write_json
from wiwo_ma.platform.config import ROOT, fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import PhysicalWorld, constrained_target

OUT = ROOT / "artifacts/neural_wireless_environment_v1"
# All arms in a group share the same receiver layout and physical time.
# Two whole receiver layouts and four query poses never contribute to fitting.
SITES = (
    ("train", 0., 0., 0.),
    ("train", -.008, .004, -.48),
    ("train", .010, -.003, .54),
    ("train", .020, .006, -.65),
    ("train", -.022, -.010, .71),
    ("validation", 0., 0., .31),
    ("region", .045, -.029, .36),
    ("region", -.055, .042, -.32),
)
ARMS = (
    ("control", 0., 0., ()),
    ("half_mm", .0005, 0., (1, 6, 10, 15)),
    ("rotation", 0., .40, (1, 6, 10, 15)),
    ("joint", -.0035, -.52, (1, 6, 10, 15)),
)


def read(path):
    return json.loads(Path(path).read_text())


def setup():
    plan = read(STUDY / "plan.json")
    item = next(x for x in plan["groups"] if x["id"] == "v3-00-pre_entry")
    assert item["split"] == "development"
    scenes = DynamicScenes(ASSETS, "full64")
    return scenes.configuration(item), item


def site_states(cfg, site):
    branch = deepcopy(cfg)
    branch["actors"] = []
    for index, user in enumerate(branch["users"]):
        # Real world endpoints, with receiver height untouched.
        user["position_m"][0] += site["rx_shift_m"][0]
        user["position_m"][1] += site["rx_shift_m"][1]
    branch = validate(branch)
    bs = branch["base_stations"][0]
    for arm, dx, yaw, moved in ARMS:
        world = PhysicalWorld(branch)
        commands = []
        for panel, spec in enumerate(bs["panels"]):
            parity = (-1) ** panel
            baseline = site["pose_factor"]
            dp = parity * (baseline * .010 + (dx if panel in moved else 0.))
            dr = parity * np.deg2rad(baseline * .50 + (yaw if panel in moved else 0.))
            if dp or dr:
                commands.append(
                    constrained_target(branch, bs["id"], spec["id"], [dp, 0., 0.], [0., 0., dr])
                )
        if commands:
            world.submit_many(commands)
        state = world.advance_to(.6)
        assert all(row["completed"] for row in state["mechanics"])
        assert (len(state["tx_port_positions"]), len(state["rx_port_positions"])) == (64, 40)
        yield arm, branch, state, commands


def freeze(out):
    if (out / "plan.json").exists():
        raise FileExistsError(out / "plan.json")
    cfg, item = setup()
    sites = [
        dict(id=f"static-{index:02d}", split=split, rx_shift_m=[x, y], pose_factor=state)
        for index, (split, x, y, state) in enumerate(SITES)
    ]
    for site in sites:
        arms = list(site_states(cfg, site))
        control = arms[0][2]
        for _, _, state, _ in arms:
            np.testing.assert_array_equal(control["rx_port_positions"], state["rx_port_positions"])
            assert state["timestamp"] == control["timestamp"]
        site["arms"] = [dict(arm=arm, physical_sha256=physical_hash(state))
                        for arm, _, state, _ in arms]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "plan.json", dict(
        schema="dcn-static-v1", source=item["id"], source_sha256=digest(STUDY / "plan.json"),
        base_fingerprint=fingerprint(cfg), radio=cfg["radio"], rt=cfg["rt"],
        layout=[16, 64, 40, 64], sites=sites,
    ))


def physical_hash(state):
    from hashlib import sha256

    from wiwo_ma.platform.storage import plain

    return sha256(json.dumps(plain(state), sort_keys=True, allow_nan=False).encode()).hexdigest()


def capture(out, lane, lanes):
    plan = read(out / "plan.json")
    assert digest(STUDY / "plan.json") == plan["source_sha256"]
    cfg, _ = setup()
    assert fingerprint(cfg) == plan["base_fingerprint"]
    smoke = read(DEFAULT_ROOT / "smoke-current.json")
    smoke_dir = Path(smoke["directory"])
    for filename, key in (("run.json", "run_sha256"), ("runtime.json", "runtime_sha256"),
                          ("completed-states.json", "commit_sha256")):
        assert digest(smoke_dir / filename) == smoke[key]
    admitted_run(smoke_dir, "smoke", 2)
    folder = out / "static-native" / f"lane-{lane}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _capture(folder, plan, cfg, lane, lanes, digest(out / "plan.json"), smoke)


def _capture(folder, plan, cfg, lane, lanes, plan_hash, smoke):
    started = perf_counter()
    runtime = audit_host()
    assert runtime["runtime_versions"] == smoke["versions"]
    variant = initialize_cuda(runtime)
    engine = None

    def check():
        if perf_counter() - started > 1200:
            raise TimeoutError("Static pilot lane exceeded 1,200 seconds")
        if engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA) > 24 * 2**30:
            raise RuntimeError("Static pilot exceeded 24 GiB allocator watermark")

    run = dict(status="running", variant=variant, gpu=os.environ["CUDA_VISIBLE_DEVICES"],
               versions=runtime["runtime_versions"], plan_sha256=plan_hash,
               smoke_run_sha256=smoke["run_sha256"], states={})
    try:
        for site in plan["sites"][lane::lanes]:
            for arm, config, state, commands in site_states(cfg, site):
                check()
                key = f"{site['id']}-{arm}"
                expected = next(a["physical_sha256"] for a in site["arms"] if a["arm"] == arm)
                assert physical_hash(state) == expected
                dest = folder / key
                if dest.exists():
                    row = read(dest / "receipt.json")
                    verify(dest, row, expected, plan_hash)
                    run["states"][key] = row
                    continue
                native, subset, _ = compact(config, state, 4)
                if engine is None:
                    before = perf_counter()
                    engine = NativeRT(native, check_budget=check)
                    run["scene_init_s"] = perf_counter() - before
                else:
                    engine.config = native
                attempt = folder / f".{key}-{os.getpid()}"
                evidence, h = solve(engine, subset, native, attempt, True, check)
                assert h.shape == (40, 1, 64, 64) and np.isfinite(h).all() and np.any(h)
                write_json(attempt / "physical-state.json", state)
                evidence.update(site=site["id"], arm=arm, split=site["split"], actions=commands,
                                plan_sha256=plan_hash, physical_sha256=expected,
                                configuration_sha256=fingerprint(native),
                                native_source_sha256=smoke["native_rt_sha256"])
                write_json(attempt / "receipt.json", evidence)
                attempt.rename(dest)
                run["states"][key] = evidence
                write_json(folder / "run.json", run)
                print(key, f"{evidence['solve_wall_s']:.3f} s", flush=True)
        run["status"] = "completed"
    except BaseException as exc:
        run.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if engine is not None:
            engine.close()
        run["wall_s"] = perf_counter() - started
        write_json(folder / "run.json", run)


def verify(folder, receipt, expected, plan_hash):
    assert receipt["physical_sha256"] == expected
    assert receipt["plan_sha256"] == plan_hash
    assert physical_hash(read(folder / "physical-state.json")) == expected
    assert fingerprint(read(folder / "native-config.json")) == receipt["configuration_sha256"]
    assert digest(folder / "channel.npz") == receipt["CSI_sha256"]
    assert receipt["H_shape"] == [40, 1, 64, 64]
    assert set(receipt["paths"]) == {p.name for p in folder.glob("paths-*.npz")}
    for name, evidence in receipt["paths"].items():
        assert digest(folder / name) == evidence["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "capture"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=4)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.out)
    else:
        assert 0 <= args.lane < args.lanes <= 4
        capture(args.out, args.lane, args.lanes)


if __name__ == "__main__":
    main()
