"""Time physical graph updates with legal counterfactuals and one L40 scorer."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from pnwo_anchor_timing import receive, transmit

STUDY = Path("artifacts/neural_sim_v3/production-01/dynamic-propagation-support-v4")
V3 = STUDY.parent / "cir-continuous-operator-v3"


def worker(weights):
    import torch
    from pnwo_support_fit import ChainScore

    torch.set_num_threads(1)
    net = ChainScore("physical").cuda().eval()
    net.load_state_dict(torch.load(weights, weights_only=True))
    pipe = sys.stdout.buffer
    transmit(pipe, dict(device=torch.cuda.get_device_name(0)))
    warm = False
    while True:
        msg, blob = receive(sys.stdin.buffer)
        if msg is None:
            break
        with torch.inference_mode():
            with np.load(BytesIO(blob), allow_pickle=False) as package:
                x, p, u = (torch.from_numpy(package[k]).cuda() for k in ("x", "p", "u"))
            if not warm:
                net(x, p, u)
                warm = True
            torch.cuda.synchronize()
            start = perf_counter()
            score = net(x, p, u)
            torch.cuda.synchronize()
            cuda = perf_counter() - start
            transmit(pipe, dict(scorer_s=cuda), dict(score=score.cpu().numpy()))


def anchor_input(index):
    from pnwo_cir_capture import read, ports
    from pnwo_identity_study import keyed_rows

    folder = V3 / f"native-lane-{index}"
    run = read(folder / "run.json")
    assert run["group"]["split"] == "development"
    rays = []
    for path in sorted((folder / "control-2").glob("paths-*.npz")):
        with np.load(path, allow_pickle=False) as f:
            x = dict(f)
        x["tx_port"] = ports(2)[x["tx_port"]]
        rays.append(x)
    return run["group"], run["captures"]["control-2"]["solve_wall_s"], keyed_rows(rays)


def stage(
    group,
    lane_anchor,
    anchor_keys,
    mesh,
    graph,
    scenes,
    proc,
    counts,
    workers,
    deduplicated=False,
):
    from pnwo_cir_capture import read
    from pnwo_cir_mechanics import SharedWorld, bank, init_worker, move
    from pnwo_dynamic_corpus import LEAD_TICKS
    from pnwo_support_graph import validated, synthesize

    cfg = scenes.configuration(group)
    root = perf_counter()
    world = SharedWorld(cfg, scenes.vehicle)
    tick = group["tick"]
    world.advance_to((tick - LEAD_TICKS) / 100)
    snap = world.snapshot()
    actions = bank(cfg)
    source = next(
        i
        for i in range(4)
        if read(V3 / f"native-lane-{i}" / "run.json")["group"]["id"] == group["id"]
    )
    control = read(V3 / f"native-lane-{source}" / "physical-control.json")
    timing = []
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("fork"),
        initializer=init_worker,
        initargs=(cfg, scenes.vehicle, snap, tick),
    ) as pool:
        pool.submit(move, actions[0]).result()
        setup = perf_counter() - root
        for n in counts:
            t = perf_counter()
            states = [control, *pool.map(move, actions[:n], chunksize=1)]
            mechanical = perf_counter() - t
            tx_positions = [
                np.asarray(x["tx_port_positions"]).tobytes() for x in states[1:]
            ]
            assert len(set(tx_positions)) == n and all(
                x["timestamp"] == control["timestamp"] for x in states
            )
            g = graph.propose(states, anchor_keys)
            start = perf_counter()
            transmit(
                proc.stdin,
                {},
                dict(x=g.raw, p=g.physics, u=np.array([u for u, _ in g.rows])),
            )
            stats, blob = receive(proc.stdout)
            if stats is None:
                raise RuntimeError("CUDA path scorer closed before replying")
            with np.load(BytesIO(blob), allow_pickle=False) as arr:
                score = arr["score"]
            neural_rank = perf_counter() - start
            modes = {}
            for k, routes in (
                ("local", g.history),
                ("heuristic", g.selected(g.rank)[0]),
                ("physical", g.selected(score)[0]),
            ):
                finite_s = readout = output_power = 0.0
                checks = 0
                if deduplicated:
                    fields, pos, detail = validated(g.scene, routes, states, cfg)
                    h, used = synthesize(fields, pos, cfg, states, mesh, compact=True)
                    finite_s = detail["seconds"]
                    checks = detail["candidate_port_checks"]
                    start_read = perf_counter()
                    for start_tile in range(1, len(states), 8):
                        # Gather every Full64 output in bounded chunks from
                        # the already evaluated exact source pose set.
                        packed = h[:, pos[start_tile : start_tile + 8]].transpose(
                            1, 0, 2, 3
                        )
                        assert (
                            packed.shape[1:] == (40, 64, 64)
                            and np.isfinite(packed).all()
                        )
                        output_power += float(np.vdot(packed, packed).real)
                    readout = used + perf_counter() - start_read
                else:
                    for start_tile in range(1, len(states), 8):
                        tile = [control, *states[start_tile : start_tile + 8]]
                        fields, pos, detail = validated(g.scene, routes, tile, cfg)
                        h, used = synthesize(fields, pos, cfg, tile, mesh)
                        assert (
                            h.shape == (len(tile), 40, 64, 64) and np.isfinite(h).all()
                        )
                        finite_s += detail["seconds"]
                        readout += used
                        checks += detail["candidate_port_checks"]
                        output_power += float(np.vdot(h[1:], h[1:]).real)
                elapsed = mechanical + g.feature_s + finite_s + readout
                if k == "physical":
                    elapsed += neural_rank
                modes[k] = dict(
                    seconds=finite_s,
                    candidate_port_checks=checks,
                    candidates=sum(map(len, routes)),
                    synthesis_s=readout,
                    warm_request_s=elapsed,
                    refresh_charged_s=elapsed + lane_anchor,
                    predicted_power=output_power,
                )
            row = dict(
                count=n,
                mechanical_s=mechanical,
                graph_s=g.feature_s,
                sparse_capture_s=lane_anchor,
                score_with_ipc_s=neural_rank,
                **stats,
                modes=modes,
            )
            timing.append(row)
            print(
                group["id"],
                n,
                {k: round(v["refresh_charged_s"], 3) for k, v in modes.items()},
                flush=True,
            )
    return dict(group=group["id"], process_setup_s=setup, rows=timing)


def main(a):
    from nwt_native_support import SpecularFaces
    from pnwo_dynamic_corpus import ASSETS, DynamicScenes
    from pnwo_dynamic_dataset import DEFAULT_HIT
    from pnwo_high_order import FirstHit, Mesh
    from pnwo_support_graph import CandidateGraph
    from wiwo_ma.neural_sim_v3.native import write_json

    if a.out.exists():
        raise FileExistsError(a.out)
    begun = perf_counter()
    group, cost, rows = anchor_input(0)
    scenes = DynamicScenes(ASSETS, "full64")
    cfg = scenes.configuration(group)
    mesh = Mesh(cfg, FirstHit(DEFAULT_HIT), "full64")
    graph = CandidateGraph(mesh, SpecularFaces(cfg, ASSETS))
    init = perf_counter() - begun
    cli = [a.python, str(Path(__file__)), "worker", "--weights", str(a.weights)]
    with subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            info, _ = receive(proc.stdout)
            if info is None:
                raise RuntimeError("CUDA worker initialization failed")
            runs = [
                stage(
                    group,
                    cost,
                    rows,
                    mesh,
                    graph,
                    scenes,
                    proc,
                    (1, 8, 32, 128),
                    a.workers,
                    a.deduplicated,
                )
            ]
            runs.append(
                stage(
                    *anchor_input(2),
                    mesh,
                    graph,
                    scenes,
                    proc,
                    (1,),
                    a.workers,
                    a.deduplicated,
                )
            )
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("CUDA worker stopped")
    write_json(
        a.out,
        dict(
            worker=info,
            deduplicated=a.deduplicated,
            mesh_init_s=init,
            run=runs,
            scope="Each measured stage counted once; anchor cost from the same actual 32-TX capture is charged once. Targets are legal, unlabelled online actions.",
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("worker", "measure"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=STUDY / "live.json")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--python", default="/root/anaconda3/envs/pointnet_gpu/bin/python")
    p.add_argument("--deduplicated", action="store_true")
    a = p.parse_args()
    worker(a.weights) if a.command == "worker" else main(a)
