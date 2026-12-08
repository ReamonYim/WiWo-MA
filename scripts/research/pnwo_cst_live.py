"""Time an actually legal 1/128-action Full64 request with no RT or candidate search."""

import argparse
from pathlib import Path
import io
import subprocess
import sys
from time import perf_counter

import numpy as np

from pnwo_dynamic_live import next_request, receive, send

ROOT = Path(__file__).resolve().parents[2]


def mechanical_worker(a):
    from nwt_mechanics_fast import BranchWorld
    from pnwo_cst_data import SceneEncoder
    from pnwo_dynamic_corpus import (
        ASSETS,
        DEFAULT_ROOT,
        LEAD_TICKS,
        schedule,
        DynamicScenes,
    )
    from wiwo_ma.neural_sim_v2.town import TownWorld
    from wiwo_ma.platform.physics import constrained_target
    from wiwo_ma.platform.storage import plain

    plan = schedule(DEFAULT_ROOT / "plan.json")
    route = [t["item"] for t in plan["tasks"] if t["item"]["route_id"] == "route-04"]
    markers = {d["event"]: d for d in route}
    first, next_pose = markers["pre_entry"], markers["specular_birth"]
    t0 = perf_counter()
    scenes = DynamicScenes(ASSETS, "full64")
    cfg = scenes.configuration(first)
    encoder = SceneEncoder(cfg)
    world = BranchWorld(cfg, scenes.vehicle)
    original = TownWorld(cfg, scenes.vehicle)
    prefix = (first["tick"] - LEAD_TICKS) / 100
    world.advance_to(prefix)
    original.advance_to(prefix)
    base = cfg["base_stations"][0]
    commands = []
    for index in range(128):
        frac = (index + 1) / 129
        panels = [1, 6] if index % 2 else [10, 15]
        commands.append(
            [
                constrained_target(
                    cfg,
                    base["id"],
                    base["panels"][i]["id"],
                    [frac * 0.001 * (-1) ** j, 0, 0],
                    [0, 0, frac * 0.0005 * (-1) ** j],
                )
                for j, i in enumerate(panels)
            ]
        )

    def execute(w, snap, action, tick):
        w.restore(snap)
        w.submit_many(action)
        state = w.advance_to(tick / 100)
        if not all(m["completed"] for m in state["mechanics"]):
            raise ValueError("An action failed to settle")
        return state

    initial = world.snapshot()
    x = execute(world, initial, commands[0], first["tick"])
    expected = execute(original, original.snapshot(), commands[0], first["tick"])
    if plain(x) != plain(expected):
        raise ValueError("The fast mechanical advance changed the physical state")
    world.restore(initial)
    send(
        dict(
            stage="setup",
            geometry_scene_init_and_prefix_s=perf_counter() - t0,
            exact_mechanics=True,
        )
    )
    next_request()
    for n, item, repeats in ((1, first, 4), (128, next_pose, a.batch_repeats)):
        for repeat in range(repeats):
            t0 = perf_counter()
            world.advance_to((item["tick"] - LEAD_TICKS) / 100)
            snap = world.snapshot()
            prefix_s = perf_counter() - t0
            earlier = route[item["step"] - 1]["tick"] / 100
            p, _, v, _ = scenes.vehicle.track.pose(earlier)
            history = (earlier, p, v)
            poses = set()
            for base_idx in range(0, n, a.tile):
                t0 = perf_counter()
                subset = commands[base_idx : min(n, base_idx + a.tile)]
                states = [
                    execute(world, snap, command, item["tick"]) for command in subset
                ]
                mechanics = perf_counter() - t0
                poses.update(
                    np.asarray(x["tx_port_positions"]).tobytes() for x in states
                )
                packet, _, geo = encoder.encode(cfg, states, history)
                send(
                    dict(
                        stage="packet",
                        count=n,
                        repeat=repeat,
                        batch=len(states),
                        event=item["event"],
                        mechanics_s=mechanics,
                        prefix_s=prefix_s if not base_idx else 0.0,
                        geometry_s=geo,
                    ),
                    {
                        k: packet[k]
                        for k in (
                            "env",
                            "scene",
                            "temporal",
                            "query",
                            "direct",
                            "carrier_factor",
                            "delay_s",
                        )
                    },
                )
                next_request()
            if len(poses) != n:
                raise ValueError(
                    "Action bank does not contain the expected distinct positions"
                )
            world.restore(snap)
    send(dict(stage="done"))


def measure(a):
    import torch
    from pnwo_cst_fit import digest, load_model, read, save

    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(a.threads)
    basename = a.fit / "frozen.json"
    freeze = read(basename)
    model = load_model(a.fit, freeze, freeze["primary"], device)
    if model.spec.candidate:
        raise ValueError(
            "Candidate-free device report requires a candidate-free frozen primary"
        )
    output = a.fit / f"live-{device.type}.json"
    if output.exists():
        raise FileExistsError(output)
    offsets = torch.arange(-32, 32, device=device, dtype=torch.float64) * 30_000

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def timer(fn):
        sync()
        now = perf_counter()
        value = fn()
        sync()
        return value, perf_counter() - now

    child = [
        str(a.geometry_python),
        str(Path(__file__).resolve()),
        "--geometry-worker",
        "--tile",
        str(a.tile),
        "--batch-repeats",
        str(a.batch_repeats),
    ]
    records = []
    setup = None
    warmup = 0.0
    warmed_batches = set()
    with subprocess.Popen(child, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:

        def advance():
            start = perf_counter()
            proc.stdin.write(b"r")
            proc.stdin.flush()
            return start

        start = perf_counter()
        try:
            with torch.inference_mode():
                while True:
                    row, stream = receive(proc.stdout)
                    if row["stage"] == "setup":
                        setup = {**row, "startup_total_s": perf_counter() - start}
                        start = advance()
                        continue
                    if row["stage"] == "done":
                        break
                    with np.load(io.BytesIO(stream), allow_pickle=False) as f:
                        host = {k: torch.from_numpy(f[k]) for k in f.files}
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    d, copy_s = timer(
                        lambda: {k: v.to(device) for k, v in host.items()}
                    )
                    warm = 0.0
                    if row["batch"] not in warmed_batches:

                        def warm_shape():
                            for _ in range(4):
                                model(d, offsets)

                        _, warm = timer(warm_shape)
                        warmup += warm
                        warmed_batches.add(row["batch"])
                        if device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(device)
                    env, enc = timer(lambda: model.environment(d))
                    density, context = env
                    interactions, op = timer(lambda: model.interactions(d, context))
                    result, decode = timer(
                        lambda: model.readout(d, density, interactions, offsets)
                    )
                    h = result[0]
                    host_result, back = timer(lambda: h.cpu().numpy())
                    total = perf_counter() - start - warm
                    if (
                        host_result.shape != (row["batch"], 40, 64, 64)
                        or not np.isfinite(host_result).all()
                    ):
                        raise ValueError("Incorrect complete live output")
                    records.append(
                        dict(
                            **row,
                            service_s=total,
                            tensor_transfer_s=copy_s,
                            environment_encoder_s=enc,
                            operator_s=op,
                            decoder_s=decode,
                            readback_s=back,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
                            if device.type == "cuda"
                            else None,
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(device)
                            if device.type == "cuda"
                            else None,
                        )
                    )
                    print(
                        row["count"],
                        row["event"],
                        row["batch"],
                        round(total, 4),
                        flush=True,
                    )
                    start = advance()
            if proc.wait():
                raise RuntimeError("Mechanical worker failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    aggregates = {}
    for n in (1, 128):
        result = []
        for repeat in sorted({d["repeat"] for d in records if d["count"] == n}):
            rows = [x for x in records if (x["count"], x["repeat"]) == (n, repeat)]
            if sum(x["batch"] for x in rows) != n:
                raise ValueError("Incomplete timed live bank")
            item = {
                k: sum(r[k] for r in rows)
                for k in (
                    "mechanics_s",
                    "prefix_s",
                    "geometry_s",
                    "environment_encoder_s",
                    "operator_s",
                    "decoder_s",
                    "tensor_transfer_s",
                    "readback_s",
                    "service_s",
                )
            }
            item["actions_per_s"] = n / item["service_s"]
            result.append(item)
        aggregates[str(n)] = result
    save(
        output,
        dict(
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            frozen_sha256=digest(basename),
            candidate_inputs=False,
            RT_calls=0,
            setup=setup,
            warmup_s=warmup,
            static_cache_scope="same endpoint positions within route",
            groups=aggregates,
            raw=records,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path)
    p.add_argument("--geometry-worker", action="store_true")
    p.add_argument(
        "--geometry-python", type=Path, default=ROOT / ".venv-full/bin/python"
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--batch-repeats", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    if not 0 < a.tile <= 32 or min(a.threads, a.batch_repeats) < 1:
        p.error("Invalid tile or thread count")
    if a.geometry_worker:
        mechanical_worker(a)
    elif a.fit is None:
        p.error("Provide a frozen fit")
    else:
        measure(a)


if __name__ == "__main__":
    main()
