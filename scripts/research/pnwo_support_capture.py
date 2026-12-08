"""Recheck native support near two prospectively fixed development boundaries."""

from argparse import ArgumentParser
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_cost_probe import solve
from nwt_group_store import sha_file
from pnwo_cir_capture import STUDY as V3, compact, read, state_group
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from pnwo_support_oracle import STUDY
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.native_rt import NativeRT

SITES = ("v3-00-pre_entry", "v3-01-specular_birth")
SAMPLES = (100_000, 200_000)
ARMS = ("control", "joint")


def inputs(plan, lane):
    site = lane // 2
    group = next(g for g in plan["groups"] if g["id"] == SITES[site]).copy()
    if group["split"] != "development":
        raise ValueError("V4 boundary review may only see development")
    group["tick"] += (1, -1)[site]
    group["counterfactual_tick_shift"] = (1, -1)[site]
    return group, SAMPLES[lane % 2]


def run(lane, out):
    out.mkdir(parents=True, exist_ok=False)
    plan = V3 / "plan.json"
    group, rays = inputs(read(plan), lane)
    write_json(
        out / "experiment.json",
        dict(group=group, samples_per_src=rays, source_plan_sha256=sha_file(plan)),
    )
    runtime = audit_host()
    variant = initialize_cuda(runtime)
    import drjit

    # A bounded CPU pool keeps concurrent GPU scene initialization from
    # consuming all host threads. Solver flags and seeds remain unchanged.
    drjit.set_thread_count(8)
    scenes = DynamicScenes(ASSETS, "full64")
    config, states = state_group(scenes, group)
    config["rt"]["samples_per_src"] = rays
    t = perf_counter()
    engine = None

    def guard():
        if perf_counter() - t > 800:
            raise TimeoutError("V4 boundary timing limit")
        if (
            engine
            and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)
            > 24 * 2**30
        ):
            raise RuntimeError("V4 boundary GPU allocator limit")

    native, _, _ = compact(config, states["control"][0], 4)
    engine = NativeRT(native, check_budget=guard)
    material = part_materials(read(ASSETS / "vehicle-receipt.json"), 2.8e9, "nominal")
    install_actor(engine, scenes.vehicle, material)
    record = dict(
        group=group,
        rays=rays,
        device=os.environ["CUDA_VISIBLE_DEVICES"],
        variant=variant,
        initialization_s=perf_counter() - t,
        frames={},
    )
    try:
        for arm in ARMS:
            physical, cmd = states[arm]
            _, padded, ids = compact(config, physical, 4)
            write_json(out / f"{arm}-physical.json", physical)
            state = expand_parts(padded, scenes.vehicle, engine.actors)
            proof, h = solve(engine, state, native, out / arm, True, guard)
            assert h.shape == (40, 1, len(ids), 64) and np.isfinite(h).all()
            record["frames"][arm] = dict(**proof, actions=cmd)
            write_json(out / "run.json", record)
            print(lane, arm, proof["solve_wall_s"], flush=True)
    finally:
        engine.close()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("lane", type=int, choices=range(4))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    run(a.lane, a.out or STUDY / f"boundary-{a.lane}")


if __name__ == "__main__":
    main()
