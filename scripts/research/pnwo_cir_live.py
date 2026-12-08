"""Measure real Full64 CIR acquisition, mechanical forks and L40 readout."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from pnwo_anchor_timing import receive, transmit

STUDY = Path("artifacts/neural_sim_v3/production-01/cir-continuous-operator-v3")


def worker(run):
    import torch
    from pnwo_cir_operator import FEATURES, Operator

    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    models = {k: Operator(k).to(device).eval() for k in ("tangent", "wave")}
    models["wave"].load_state_dict(
        torch.load(run / "wave.pt", map_location=device, weights_only=True)
    )
    pipe = sys.stdout.buffer
    transmit(pipe, {"device": torch.cuda.get_device_name(0)})
    warmed = set()
    with torch.inference_mode():
        while True:
            info, blob = receive(sys.stdin.buffer)
            if info is None:
                break
            start = perf_counter()
            with np.load(BytesIO(blob), allow_pickle=False) as file:
                d = {k: torch.as_tensor(file[k], device=device) for k in FEATURES}
                d["budget"] = int(file["budget"])
            torch.cuda.synchronize()
            loads = perf_counter() - start
            stats = {"load_h2d_s": loads}
            pred = {}
            for k in info.get("methods", models):
                net = models[k]
                if (k, len(d["tx"])) not in warmed:
                    for _ in range(3):
                        net(d)
                    torch.cuda.synchronize()
                    warmed.add((k, len(d["tx"])))
                time = []
                for _ in range(info.get("repeats", 5)):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    x, _ = net(d)
                    torch.cuda.synchronize()
                    time.append(perf_counter() - start)
                start = perf_counter()
                pred[k] = x[1:].cpu().numpy()
                stats[k] = dict(
                    kernel_s=median(time),
                    d2h_s=perf_counter() - start,
                    total_kernel_sample_s=sum(time),
                )
            transmit(pipe, stats, pred)


def measure(a):
    from pnwo_anchor_live import EndpointVisibility, execute
    from pnwo_anchor_mechanics import AnchorWorld
    from pnwo_cir_capture import read, state_group
    from pnwo_cir_mechanics import bank, SharedWorld, init_worker, move
    from pnwo_cst_data import SceneEncoder
    from pnwo_dynamic_corpus import DynamicScenes, ASSETS, LEAD_TICKS
    from wiwo_ma.neural_sim_v3.native import write_json

    outset = perf_counter()
    directory = STUDY / f"native-lane-{a.lane}"
    acquired = read(directory / "run.json")
    item = acquired["group"]
    scene = DynamicScenes(ASSETS, "full64")
    cfg, _ = state_group(scene, item)
    tick = item["tick"]
    engine = SharedWorld(cfg, scene.vehicle)
    engine.advance_to((tick - LEAD_TICKS) / 100)
    snap = engine.snapshot()
    actions = bank(cfg)
    encoder = SceneEncoder(cfg)
    encoder.scene.static.blocked = EndpointVisibility(
        encoder.scene.static.blocked
    ).blocked
    encoder.vehicle.blocked = EndpointVisibility(encoder.vehicle.blocked).blocked
    setup = perf_counter() - outset
    start = perf_counter()
    with np.load(
        STUDY / "pilot-pack" / f"lane{a.lane}-ports2.npz", allow_pickle=False
    ) as f:
        d = {k: f[k] for k in f.files if k not in ("H", "support")}
    archive_s = perf_counter() - start
    fields = ("tx", "query", "carrier_factor", "direct", "delay_s")
    rows = []
    parity = None
    prefix = Path(__file__).with_name("pnwo_cir_live.py")
    # Fork the CPU workers before creating the torch worker. Use identical
    # constraints and separate anchor acquisition from the online workload.
    with ProcessPoolExecutor(
        max_workers=a.workers,
        mp_context=get_context("fork"),
        initializer=init_worker,
        initargs=(cfg, scene.vehicle, snap, tick),
    ) as pool:
        pool.submit(move, actions[0]).result()
        with subprocess.Popen(
            [a.python, str(prefix), "worker", "--run", str(a.run)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc:
            try:
                ready, _ = receive(proc.stdout)
                baseline = AnchorWorld(cfg, scene.vehicle)
                phases = (
                    (("serial_v2", 128), ("parallel", 128))
                    if a.same_accuracy
                    else tuple(("parallel", n) for n in (1, 8, 32, 128))
                )
                methods = ("tangent",) if a.same_accuracy else ("tangent", "wave")
                protocol = {"methods": methods, "repeats": 1 if a.same_accuracy else 5}

                def arguments(q, i):
                    packet = dict(d)
                    for key in fields:
                        packet[key] = np.concatenate((d[key][:1], q[key][i : i + 8]))
                    return packet

                if a.same_accuracy:
                    # Prewarm both CPU process pool and GPU messages outside timed trials.
                    warm = list(pool.map(move, actions[:8], chunksize=1))
                    warm_query, _, _ = encoder.encode(cfg, warm, None)
                    transmit(proc.stdin, protocol, arguments(warm_query, 0))
                    stats, _ = receive(proc.stdout)
                    if stats is None:
                        raise ValueError("CUDA prewarm failed")
                for scheme, count in phases:
                    if a.same_accuracy:
                        encoder.scene.static.blocked.__self__.cache.clear()
                        encoder.vehicle.blocked.__self__.cache.clear()
                        encoder.static_cache.clear()
                    t = perf_counter()
                    if scheme == "serial_v2":
                        states = [
                            execute(baseline, snap, action, tick)
                            for action in actions[:count]
                        ]
                    else:
                        states = list(pool.map(move, actions[:count], chunksize=1))
                    mechanical = perf_counter() - t
                    if (
                        len(
                            {
                                np.asarray(s["tx_port_positions"]).tobytes()
                                for s in states
                            }
                        )
                        != count
                    ):
                        raise ValueError("Coincident legal action endpoints")
                    t = perf_counter()
                    query, _, _ = encoder.encode(cfg, states, None)
                    geometry = perf_counter() - t
                    t = perf_counter()
                    tiles = []
                    fields_out = []
                    for i in range(0, count, 8):
                        transmit(proc.stdin, protocol, arguments(query, i))
                        stats, res = receive(proc.stdout)
                        if stats is None:
                            raise ValueError("CUDA CIR worker stopped")
                        with np.load(BytesIO(res), allow_pickle=False) as f:
                            for key in methods:
                                assert f[key].shape == (min(8, count - i), 40, 64, 64)
                                assert np.isfinite(f[key]).all()
                            if a.same_accuracy:
                                fields_out.append(f["tangent"])
                        tiles.append(stats)
                    readout = perf_counter() - t
                    rows.append(
                        dict(
                            count=count,
                            scheme=scheme,
                            mechanical_s=mechanical,
                            geometry_s=geometry,
                            measured_combined_cuda_ipc_readout_s=readout,
                            measured_joint_pipeline_s=mechanical + geometry + readout,
                            tiles=tiles,
                        )
                    )
                    if a.same_accuracy:
                        field_out = np.concatenate(fields_out)
                        if scheme == "serial_v2":
                            parity = field_out
                        else:
                            np.testing.assert_allclose(
                                field_out, parity, rtol=2e-6, atol=1e-9
                            )
                            rows[-1]["full_csi_max_abs_against_serial"] = float(
                                abs(field_out - parity).max()
                            )
                    print(scheme, count, mechanical, geometry, readout, flush=True)
            finally:
                proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("CUDA readout worker failed")
    anchor = acquired["captures"]["control-2"]["solve_wall_s"]
    write_json(
        a.out,
        dict(
            worker=ready,
            scene_setup_s=setup,
            archive_load_s=archive_s,
            anchor_acquire_s=anchor,
            cold_with_anchor_note="One native acquisition can be shared across actions; the runtime replays that actual sparse capture.",
            measurement_note=(
                "One identical tangent model per scheme, one synchronized sample, same anchor and full CSI parity."
                if a.same_accuracy
                else "Joint timing includes both model outputs, transfers, IPC and repetitions. Kernel medians are per model."
            ),
            actions=rows,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("measure", "worker"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--python", default="/root/anaconda3/envs/pointnet_gpu/bin/python")
    p.add_argument("--out", type=Path, default=STUDY / "live.json")
    p.add_argument("--same-accuracy", action="store_true")
    a = p.parse_args()
    if a.command == "worker":
        worker(a.run)
    else:
        if a.out.exists():
            raise FileExistsError(a.out)
        measure(a)
