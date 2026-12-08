"""Freeze lawful multi-panel translations from λ/128 through λ/2."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_capture import physical_hash, smoke_admission
from dcn2_mechanics import CertifiedWorld, packet_rows
from dcn4_city import OUT, digest, read, write_json
from dcn4_runtime import ResidentV4
from nwt_cost_probe import solve
from pnwo_cir_capture import compact
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target


def experiment(out):
    root = out/"mechanical-ladder"
    root.mkdir(exist_ok=True)
    if (root/"result.json").exists():
        raise FileExistsError(root/"result.json")
    item = next(r["item"] for r in read(out/"plan.json")["groups"] if r["group"]=="space-12")
    scene = DynamicScenes(ASSETS, "full64")
    cfg = scene.configuration(item)
    clock = item["tick"]/100
    world = CertifiedWorld(cfg, scene.vehicle)
    world.advance_to(clock-1.0)
    initial = world.snapshot()
    bs = cfg["base_stations"][0]
    wavelength = 299792458./cfg["radio"]["carrier_hz"]
    arms = {}
    for divisor in (0, 128, 64, 32, 16, 8, 4, 2):
        world.restore(initial)
        dx = wavelength/divisor if divisor else 0.
        commands = [constrained_target(cfg, bs["id"], bs["panels"][k]["id"], [dx*(-1)**k, 0, 0], [0, 0, 0])
                    for k in (1, 6, 10, 15)] if divisor else []
        state = dict(world.apply(commands, clock), actors=[])
        assert all(x["completed"] for x in state["mechanics"]), divisor
        arms[str(divisor)] = state
    control = np.array(arms["0"]["tx_port_positions"])
    for other in arms.values():
        np.testing.assert_array_equal(other["rx_port_positions"], arms["0"]["rx_port_positions"])
        assert other["timestamp"]==arms["0"]["timestamp"]
    plan = dict(carrier_hz=cfg["radio"]["carrier_hz"], wavelength_m=wavelength, clock=clock,
                selected_panels=[1, 6, 10, 15],
                snapshots={k:physical_hash(s) for k,s in arms.items()},
                actual_max_TX_motion_m={k:float(np.linalg.norm(s["tx_port_positions"]-control, axis=-1).max()) for k,s in arms.items()},
                fit_sha256=digest(out/"fit/field.pt"))
    if (root/"plan.json").exists():
        assert read(root/"plan.json")==plan
    else:
        write_json(root/"plan.json", plan)
    with ResidentV4(out) as device:
        pred = device.query(packet_rows(list(arms.values())), full=True)
    psha = root/"predictions.npz"
    if psha.exists():
        with np.load(psha, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["prediction"], pred)
    else:
        np.savez_compressed(psha, prediction=pred)

    runtime = audit_host()
    assert runtime["runtime_versions"]==smoke_admission()["versions"]
    cuda = initialize_cuda(runtime)
    t0 = perf_counter()
    engine = None
    measured, records = [], {}

    def budget():
        if perf_counter()-t0>800 or engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30:
            raise RuntimeError("Frozen mechanical ladder acquisition resource limit")
    try:
        for key, s in arms.items():
            target = root/key
            if target.exists():
                rec = read(target/"receipt.json")
                assert digest(target/"channel.npz")==rec["CSI_sha256"]
                with np.load(target/"channel.npz", allow_pickle=False) as bu:
                    h = bu["H"]
            else:
                config, state, _ = compact(cfg, s, 4)
                if engine is None:
                    engine = NativeRT(config, check_budget=budget)
                engine.config = config
                temporary = root/f".{key}-{os.getpid()}"
                rec, h = solve(engine, state, config, temporary, True, budget)
                write_json(temporary/"physical-state.json", s)
                write_json(temporary/"receipt.json", rec)
                temporary.rename(target)
            measured.append(h[:, 0])
            records[key] = rec
            print("ladder", key, rec["solve_wall_s"], flush=True)
        y = np.stack(measured)
        h = pred[1:]-pred[:1]
        exact = y[1:]-y[:1]
        energy = (abs(exact)**2).sum((1, 2, 3))
        err = (abs(h-exact)**2).sum((1, 2, 3))
        write_json(root/"result.json", dict(cases=list(arms)[1:], records=records, plan=plan,
            true_delta_energy=energy, absolute_error=err, delta_NMSE=err/energy.clip(1e-30),
            wall_s=perf_counter()-t0, variant=cuda, no_actor=True))
    finally:
        if engine:
            engine.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    experiment(p.parse_args().out)
