"""Measure real legal Full64 actions through geometry and a frozen Torch operator."""

import argparse
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROOT_DATA = ROOT / "artifacts/neural_sim_v3/production-01/dynamic-144"
DEFAULT_HIT = (
    ROOT_DATA.parent
    / "corpus-504/accelerated/physics-study/pnwo-high-order/mesh-2048/first-hit.so"
)


def send(metadata, field=None):
    wire = sys.stdout.buffer
    envelope = json.dumps(metadata).encode()
    payload = io.BytesIO()
    if field is not None:
        np.savez(payload, **field)
    data = payload.getbuffer()
    wire.write(struct.pack(">QQ", len(envelope), len(data)))
    wire.write(envelope)
    wire.write(data)
    wire.flush()


def receive(worker):
    header = worker.read(16)
    if len(header) != 16:
        raise RuntimeError(
            "Geometry worker stopped before delivering a complete packet"
        )
    info, raw = struct.unpack(">QQ", header)
    metadata = json.loads(worker.read(info))
    data = worker.read(raw)
    if len(data) != raw:
        raise RuntimeError("Truncated live geometry packet")
    return metadata, data


def next_request():
    if sys.stdin.buffer.read(1) != b"r":
        raise RuntimeError("Timing supervisor stopped")


def geometry(a):
    from nwt_mechanics_fast import BranchWorld
    from pnwo_dynamic_corpus import ASSETS, LEAD_TICKS, DynamicScenes, schedule
    from pnwo_dynamic_dataset import MODEL_KEYS
    from pnwo_dynamic_geometry import prepare_actions
    from pnwo_high_order import FirstHit, Mesh
    from pnwo_local_modes import LocalModes
    from wiwo_ma.neural_sim_v2.town import TownWorld
    from wiwo_ma.platform.physics import constrained_target
    from wiwo_ma.platform.storage import plain

    data = schedule(a.root / "plan.json")
    samples = {
        x["item"]["event"]: x["item"]
        for x in data["tasks"]
        if x["item"]["route_id"] == "route-04"
    }
    one, many = samples["pre_entry"], samples["specular_birth"]
    if one["tick"] >= many["tick"]:
        raise ValueError("Benchmark must progress through a moving actor event")
    start = perf_counter()
    scenes = DynamicScenes(ASSETS, "full64")
    cfg = scenes.configuration(one)
    mesh = Mesh(cfg, FirstHit(a.first_hit), "full64")
    locator = LocalModes(mesh)
    world = BranchWorld(cfg, scenes.vehicle)
    original = TownWorld(cfg, scenes.vehicle)
    neutral_time = (one["tick"] - LEAD_TICKS) / 100
    world.advance_to(neutral_time)
    original.advance_to(neutral_time)
    base = cfg["base_stations"][0]
    commands = []
    for index in range(128):
        r = (index + 1) / 129
        ids = [1, 6] if index % 2 else [10, 15]
        commands.append(
            [
                constrained_target(
                    cfg,
                    base["id"],
                    base["panels"][i]["id"],
                    [r * 0.001 * (-1) ** j, 0, 0],
                    [0, 0, r * 0.0005 * (-1) ** j],
                )
                for j, i in enumerate(ids)
            ]
        )

    def move(w, snapshot, actions, tick):
        w.restore(snapshot)
        w.submit_many(actions)
        state = w.advance_to(tick / 100)
        if not all(m["completed"] for m in state["mechanics"]):
            raise ValueError("Timing action did not settle")
        return state

    keep = world.snapshot()
    reference = move(original, original.snapshot(), commands[0], one["tick"])
    check = move(world, keep, commands[0], one["tick"])
    if plain(reference) != plain(check):
        raise AssertionError("Optimized and original mechanical snapshots disagree")
    world.restore(keep)
    send(
        dict(stage="setup", seconds=perf_counter() - start, exact_mechanics_parity=True)
    )
    next_request()

    for count in a.counts:
        for repetition in range(a.single_repeats if count == 1 else 1):
            item = one if count == 1 else many
            history = perf_counter()
            world.advance_to((item["tick"] - LEAD_TICKS) / 100)
            snapshot = world.snapshot()
            prefix_s = perf_counter() - history
            identities = set()
            for first in range(0, count, a.tile):
                start = perf_counter()
                take = commands[first : min(first + a.tile, count)]
                states = [move(world, snapshot, cmd, item["tick"]) for cmd in take]
                mechanics_s = perf_counter() - start
                identities.update(
                    np.asarray(s["tx_port_positions"]).tobytes() for s in states
                )
                packet, geometry_report = prepare_actions(mesh, cfg, states, locator)
                fields = {
                    key: packet[key]
                    for key in ("inverse", "dims", "offsets", "carrier")
                }
                for order in range(4):
                    prefix = f"o{order}_"
                    if prefix + "link" in packet:
                        use = ("link", "length", "direct") if order == 0 else MODEL_KEYS
                        fields.update(
                            {prefix + key: packet[prefix + key] for key in use}
                        )
                actor = states[0]["actors"][0]
                fields.update(
                    rotation=actor["rotation_matrix"], velocity=actor["velocity_m_s"]
                )
                send(
                    dict(
                        stage="frame",
                        count=count,
                        repetition=repetition,
                        tile=len(states),
                        event=item["event"],
                        prefix_s=prefix_s if first == 0 else 0.0,
                        mechanics_s=mechanics_s,
                        **{
                            key: geometry_report[key]
                            for key in ("geometry_s", "discovery_s")
                        },
                        **locator.last,
                    ),
                    fields,
                )
                next_request()
            if len(identities) != count:
                raise ValueError(
                    "Benchmark did not exercise that many distinct legal actions"
                )
            world.restore(snapshot)
    send(dict(stage="done"))


def blocked_split(torch, packet):
    common = ("dims", "inverse", "carrier", "offsets")
    static, actor = ({k: packet[k] for k in common} for _ in range(2))
    for order in range(4):
        prefix = f"o{order}_"
        current = {k: v for k, v in packet.items() if k.startswith(prefix)}
        if not order:
            static.update(current)
        elif current:
            moving = current[prefix + "actor_bounces"].any(dim=-1)
            for target, gate in ((static, ~moving), (actor, moving)):
                target.update({k: v[gate] for k, v in current.items()})
    return static, actor


def measure(a):
    import torch
    from pnwo_dynamic_jones import channel
    from pnwo_dynamic_train import digest, load_locked, save_json

    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Visible CUDA device required")
    frozen, _, models = load_locked(a.fit, device)
    model = models["jones"]
    result_path = a.fit / f"live-{device.type}.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    worker = [
        str(a.geometry_python),
        str(Path(__file__).resolve()),
        "--geometry-worker",
        "--root",
        str(a.root),
        "--first-hit",
        str(a.first_hit),
        "--tile",
        str(a.tile),
        "--single-repeats",
        str(a.single_repeats),
        "--counts",
        *map(str, a.counts),
    ]

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def elapsed(fn):
        sync()
        t = perf_counter()
        value = fn()
        sync()
        return value, perf_counter() - t

    rows = []
    setup = None
    with subprocess.Popen(
        worker, stdout=subprocess.PIPE, stdin=subprocess.PIPE
    ) as proc:

        def ready():
            started = perf_counter()
            proc.stdin.write(b"r")
            proc.stdin.flush()
            return started

        begun = perf_counter()
        try:
            with torch.inference_mode():
                while True:
                    meta, content = receive(proc.stdout)
                    worker_elapsed = perf_counter() - begun
                    if meta["stage"] == "setup":
                        setup = dict(**meta, cold_service_setup_s=worker_elapsed)
                        begun = ready()
                        continue
                    if meta["stage"] == "done":
                        break
                    with np.load(io.BytesIO(content), allow_pickle=False) as unpacked:
                        host = {
                            k: torch.from_numpy(unpacked[k]) for k in unpacked.files
                        }
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    packet, transfer_s = elapsed(
                        lambda: {k: v.to(device) for k, v in host.items()}
                    )
                    actor = dict(
                        rotation_matrix=packet["rotation"],
                        velocity_m_s=packet["velocity"],
                    )
                    physical, split_s = elapsed(lambda: blocked_split(torch, packet))
                    static, dynamic = physical
                    warmup_s = 0.0
                    if not rows:
                        warm_start = perf_counter()
                        # Warm Torch's kernels at the representative live shape.
                        for _ in range(2):
                            _ = channel(None, static)
                            _ = channel(None, dynamic)
                            _ = channel(model, dynamic, actor)
                        sync()
                        warmup_s = perf_counter() - warm_start
                    base, static_s = elapsed(lambda: channel(None, static))
                    proposed, proposed_s = elapsed(
                        lambda: base + channel(model, dynamic, actor)
                    )
                    _, readback_q = elapsed(lambda: proposed.cpu().numpy())
                    observed_service_s = perf_counter() - begun - warmup_s
                    baseline, baseline_s = elapsed(
                        lambda: base + channel(None, dynamic)
                    )
                    _, readback_p = elapsed(lambda: baseline.cpu().numpy())
                    if proposed.shape != (meta["tile"], 40, 64, 64) or not bool(
                        torch.isfinite(proposed).all()
                    ):
                        raise ValueError("Unexpected live output")
                    common = meta["prefix_s"] + meta["mechanics_s"] + meta["geometry_s"]
                    peak_alloc = (
                        torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda"
                        else None
                    )
                    peak_reserved = (
                        torch.cuda.max_memory_reserved(device)
                        if device.type == "cuda"
                        else None
                    )
                    local_overhead = max(0.0, worker_elapsed - common)
                    prepared_host_decode_s = max(
                        0.0,
                        observed_service_s
                        - worker_elapsed
                        - transfer_s
                        - split_s
                        - static_s
                        - proposed_s
                        - readback_q,
                    )
                    rows.append(
                        dict(
                            **meta,
                            worker_wall_s=worker_elapsed,
                            worker_pipe_overhead_estimate_s=local_overhead,
                            packet_decode_upper_bound_s=prepared_host_decode_s,
                            transfer_s=transfer_s,
                            split_s=split_s,
                            static_wave_s=static_s,
                            physical_actor_wave_s=baseline_s,
                            neural_actor_wave_s=proposed_s,
                            physical_readback_s=readback_p,
                            neural_readback_s=readback_q,
                            observed_neural_service_s=observed_service_s,
                            paired_physical_service_s=observed_service_s
                            - proposed_s
                            - readback_q
                            + baseline_s
                            + readback_p,
                            physical_compute_total_s=common
                            + transfer_s
                            + split_s
                            + static_s
                            + baseline_s
                            + readback_p,
                            neural_compute_total_s=common
                            + transfer_s
                            + split_s
                            + static_s
                            + proposed_s
                            + readback_q,
                            peak_gpu_allocated_bytes=peak_alloc,
                            peak_gpu_reserved_bytes=peak_reserved,
                        )
                    )
                    print(
                        meta["count"],
                        meta["event"],
                        "tile",
                        meta["tile"],
                        "mechanics",
                        meta["mechanics_s"],
                        "geometry",
                        meta["geometry_s"],
                        "Jones wave",
                        proposed_s,
                        flush=True,
                    )
                    begun = ready()
            if proc.wait() != 0:
                raise RuntimeError("Live geometry worker failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    by_count = {}
    for n in a.counts:
        groups = []
        for rep in range(a.single_repeats if n == 1 else 1):
            subset = [r for r in rows if r["count"] == n and r["repetition"] == rep]
            if sum(r["tile"] for r in subset) != n:
                raise RuntimeError("Incomplete timed query")
            keys = (
                "mechanics_s",
                "geometry_s",
                "neural_actor_wave_s",
                "static_wave_s",
                "physical_compute_total_s",
                "neural_compute_total_s",
                "observed_neural_service_s",
                "paired_physical_service_s",
                "transfer_s",
            )
            item = {key: sum(r[key] for r in subset) for key in keys}
            item.update(
                actions_per_s=n / item["observed_neural_service_s"],
                physical_actions_per_s=n / item["paired_physical_service_s"],
                static_cache_hits=sum(r["static_cache_hit"] for r in subset),
                actor_cache_hits=sum(r["local_cache_hit"] for r in subset),
            )
            groups.append(item)
        by_count[str(n)] = groups
    save_json(
        result_path,
        dict(
            frozen_sha256=digest(frozen),
            device=str(device),
            scope=(
                "Legal mechanics + dynamic geometry + host/device transfer + full coherent field + readback. "
                "Neural service includes delivery and serialization. The paired physical service "
                "uses the same measured preparation and substitutes its measured actor synthesis/readback. "
                "Process start and kernel warmups are separate. Compute-only subtotals exclude IPC."
            ),
            setup=setup,
            counts=by_count,
            batches=rows,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry-worker", action="store_true")
    p.add_argument(
        "--geometry-python", type=Path, default=ROOT / ".venv-full/bin/python"
    )
    p.add_argument("--root", type=Path, default=ROOT_DATA)
    p.add_argument("--first-hit", type=Path, default=DEFAULT_HIT)
    p.add_argument("--fit", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--counts", type=int, nargs="+", default=[1, 128])
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--single-repeats", type=int, default=3)
    a = p.parse_args()
    if (
        a.counts != sorted(set(a.counts))
        or min(a.tile, a.single_repeats, a.threads, *a.counts) < 1
        or max(a.counts) > 128
    ):
        p.error(
            "Use ascending unique action counts up to 128 and positive resource bounds"
        )
    if a.geometry_worker:
        geometry(a)
    elif a.fit is None:
        p.error("A frozen trained model is required for timing")
    else:
        measure(a)


if __name__ == "__main__":
    main()
