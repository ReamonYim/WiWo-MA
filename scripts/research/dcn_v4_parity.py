"""Compare V4 exact endpoint reuse against isolated Full64 action evaluation."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_native_support import SpecularFaces
from pnwo_anchor_live import execute
from pnwo_anchor_mechanics import AnchorWorld
from pnwo_cir_mechanics import SharedWorld, bank
from pnwo_dynamic_corpus import ASSETS, DynamicScenes, LEAD_TICKS
from pnwo_dynamic_dataset import DEFAULT_HIT
from pnwo_high_order import FirstHit, Mesh
from pnwo_support_graph import CandidateGraph, synthesize, validated
from pnwo_support_live import anchor_input
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.storage import encode


def run(out, count):
    if out.exists():
        raise FileExistsError(out)
    started = perf_counter()
    group, _, keys = anchor_input(0)
    scenes = DynamicScenes(ASSETS, "full64")
    cfg = scenes.configuration(group)
    world = SharedWorld(cfg, scenes.vehicle)
    before = AnchorWorld(cfg, scenes.vehicle)
    for w in (world, before):
        w.advance_to((group["tick"] - LEAD_TICKS) / 100)
    snap = world.snapshot()
    assert encode(snap) == encode(before.snapshot())
    control = world.advance_to(group["tick"] / 100)
    states = [control]
    for action in bank(cfg)[:count]:
        optimized = execute(world, snap, action, group["tick"])
        isolated = execute(before, snap, action, group["tick"])
        assert encode(optimized) == encode(isolated)
        assert encode(world.snapshot()) == encode(before.snapshot())
        states.append(optimized)
    mesh = Mesh(cfg, FirstHit(DEFAULT_HIT), "full64")
    graph = CandidateGraph(mesh, SpecularFaces(cfg, ASSETS)).propose(states, keys)
    mark = perf_counter()
    fields, pos, bill = validated(graph.scene, graph.history, states, cfg)
    compact, _ = synthesize(fields, pos, cfg, states, mesh, compact=True)
    shared_s = perf_counter()-mark
    ref_s = 0.
    refs = []
    pairs = []
    for i, state in enumerate(states):
        t = perf_counter()
        sub = [control, state]
        operands, index, detail = validated(graph.scene, graph.history, sub, cfg)
        dense, _ = synthesize(operands, index, cfg, sub, mesh)
        ref_s += perf_counter()-t
        pred = compact[:, pos[i]]
        expect = dense[-1]
        err = abs(pred - expect)
        valid = abs(expect) > 1e-11
        angle = np.angle(pred[valid] * expect[valid].conj())
        np.testing.assert_allclose(pred, expect, rtol=1e-10, atol=5e-14)
        refs.append(expect)
        pairs.append(dict(state=i, complex_max_abs=float(err.max()), equal_bits=bool(np.array_equal(pred, expect)),
                          phase_p95_deg=float(np.quantile(abs(angle), .95)*180/np.pi),
                          phase_max_deg=float(abs(angle).max(initial=0)*180/np.pi),
                          finite_checks=detail["candidate_port_checks"]))
    result = dict(count=count, shape=[len(states), 40, 64, 64], exact_terminal_and_snapshot=True,
                  shared_checks=bill["candidate_port_checks"], shared_s=shared_s, isolated_s=ref_s,
                  cases=pairs, wall_s=perf_counter()-started,
                  delta_max_abs=float(np.max(np.abs((compact[:, pos[1:]] - compact[:, pos[:1]]) -
                                             (np.asarray(refs[1:]) - refs[0]).transpose(1, 0, 2, 3)))))
    write_json(out, result)
    print(result["delta_max_abs"], flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--count", type=int, default=8)
    a = cli.parse_args()
    run(a.out, a.count)
