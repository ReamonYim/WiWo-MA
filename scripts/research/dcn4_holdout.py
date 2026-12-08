"""Freeze and independently backcheck a new vehicle route and causal policy."""

import argparse
import fcntl
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import kendalltau, spearmanr

from dcn2_capture import smoke_admission
from dcn2_mechanics import CertifiedWorld, packet_rows
from dcn4_city import OUT, ROOT, V3, digest, read, write_json
from dcn4_runtime import ResidentV4
from nwt_cost_probe import solve
from pnwo_anchor_kernels import deployed
from pnwo_cir_capture import STUDY, compact
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, DynamicScenes
from wiwo_ma.mechanics import euler_to_matrix
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor
from wiwo_ma.platform.config import validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target


def plan(out):
    target = out/"holdout-plan.json"
    if target.exists():
        raise FileExistsError(target)
    existing = read(STUDY/"plan.json")["groups"]
    site = dict(next(t for t in existing if t["id"]=="v3-00-pre_entry"))
    seen = {t["route_sha256"] for t in existing}
    seen.update(x["item"]["route_sha256"] for x in read(DEFAULT_ROOT/"plan.json")["tasks"])
    seen.add(read(V3/"holdout-plan.json")["item"]["route_sha256"])
    seen.add(read(V3.parent/"neural_wireless_environment_v2"/"long-plan.json")["item"]["route_sha256"])
    scene = DynamicScenes(ASSETS, "full64")
    tx, rx = [np.asarray(site["witness"][key])[None] for key in ("tx_m", "rx_m")]
    witnesses = []
    for track in sorted((ROOT/"assets/town02/car_coordinate").glob("*/"+Path(site["route"]).parent.name+"/car*.csv")):
        key = digest(track)
        if key in seen:
            continue
        try:
            trajectory = scene.track(str(track.relative_to(ROOT)), key)
        except ValueError:
            continue
        end = trajectory.timestamps[-1]
        blocked = []
        for t in np.arange(.95, end-.4, .02):
            p, o, *_ = trajectory.pose(t)
            x = scene.vehicle.blocked(tx, rx, dict(position_m=p, rotation_matrix=euler_to_matrix(o)))
            if x[0]:
                blocked.append(float(t))
        if blocked and max(blocked)-min(blocked)>.06:
            witnesses.append((abs(len(blocked)-10), str(track.relative_to(ROOT)), key, end, blocked))
    _, route, key, end, blocked = min(witnesses)
    site.update(route=route, route_sha256=key, route_id="dcn4-independent")
    end = np.floor(end*10)/10
    boundary = np.array([min(blocked), max(blocked)])[:, None]
    boundary = boundary + np.array([-.07,-.034,-.013,.014,.034,.062])
    ticks = np.r_[np.linspace(.80,end-.11,10), boundary.ravel()]
    ticks = np.unique(np.rint(ticks*100).astype(int))
    write_json(target, dict(item=site, ticks=ticks, baseline_site="v3-00", route_candidates=len(witnesses),
                            geometric_witness=blocked, split="held_out", csi_used=False, speed_factor=1.,
                            receiver_motion_amplitude_m=[.024, .039]))


def moving_user_configuration(out):
    spec = read(out/"holdout-plan.json")
    scene = DynamicScenes(ASSETS, "full64")
    config = scene.configuration(spec["item"])
    end = config["timing"]["duration_s"]
    for i, dy in enumerate(spec["receiver_motion_amplitude_m"]):
        u = config["users"][i]
        r = np.asarray(u["position_m"])
        u["trajectory"] = [dict(time_s=float(t), position_m=(r+[0,dy*q,0]).tolist(),
                                orientation_deg=u["orientation_deg"])
                           for t, q in zip(np.linspace(0., end, 5), (0, 1, 0, -1, 0), strict=True)]
    return scene, validate(config)


def scenario(out, mode):
    spec = read(out/"holdout-plan.json")
    scene, config = moving_user_configuration(out)
    world = CertifiedWorld(config, scene.vehicle)
    bs = config["base_stations"][0]
    states, predictions, choices = {}, {}, []
    path = out/"holdout"/mode
    path.mkdir(exist_ok=True, parents=True)
    freeze = path/"predictions-commit.json"
    check = out/"fit/field.pt"
    check_sha = digest(check)
    with ResidentV4(out) as model:
        if mode=="route":
            step = 0
            for moment in spec["ticks"]:
                while step < moment:
                    boundary = min(moment, 40*(step//40+1))
                    commands = []
                    if step%40==0:
                        for i in (1, 9, 15):
                            commands.append(constrained_target(config, bs["id"], bs["panels"][i]["id"],
                                [np.sin(step*.021+i)*.0042,0,0], [0,0,np.sin(step*.012+i)*.006]))
                    world.apply(commands, boundary*.01)
                    step = boundary
                states[str(moment)] = world.state()
            predictions.update(zip(states, model.query(packet_rows(states.values()), full=True), strict=True))
        else:
            world.advance_to(np.floor((min(spec["geometric_witness"])-.08)*10)/10)
            for phase in range(2):
                snapshot = world.snapshot()
                t = world.time+.4
                names, endings = [], []
                for i, amount in enumerate((0., .003, -.0045, .009)):
                    world.restore(snapshot)
                    commands = [] if i==0 else [
                        constrained_target(config, bs["id"], bs["panels"][j]["id"],[amount*(-1)**j,0,0],
                                           [0,0,amount*(-1)**j/2]) for j in (1, 6, 10, 15)]
                    name = f"decision-{phase}-{i}"
                    states[name] = world.apply(commands, t)
                    names.append(name)
                    endings.append(world.snapshot())
                signal = model.query(packet_rows([states[k] for k in names]), full=True)
                predictions.update(zip(names, signal, strict=True))
                predicted = [deployed(z,z) for z in signal]
                best = int(np.argmax(predicted))
                choices.append(dict(phase=phase, arms=names, selected=best, predicted_rate=predicted))
                world.restore(endings[best])
    packet_file = path/"predictions.npz"
    if freeze.exists():
        old = read(freeze)
        assert old["checkpoint_sha256"]==check_sha and old["prediction_sha256"]==digest(packet_file)
        with np.load(packet_file, allow_pickle=False) as f:
            for key,pred in predictions.items():
                np.testing.assert_array_equal(f[key],pred)
    else:
        np.savez_compressed(packet_file, **predictions)
        write_json(freeze, dict(checkpoint_sha256=check_sha, route=spec["item"]["route_sha256"],
                                times={k:float(s["timestamp"]) for k,s in states.items()},
                                choices=choices, prediction_sha256=digest(packet_file)))
    return scene, config, states, choices, predictions, path


def capture(out, mode):
    root = out/"holdout"/mode
    root.mkdir(exist_ok=True, parents=True)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/"result.json").exists():
            raise FileExistsError(root/"result.json")
        execute(out, mode)


def execute(out, mode):
    scene, cfg, states, decisions, pred, root = scenario(out, mode)
    t0 = perf_counter()
    hardware = audit_host()
    assert hardware["runtime_versions"]==smoke_admission()["versions"]
    cuda = initialize_cuda(hardware)
    engine = None
    score, x, y = {}, [], []

    def budget():
        if perf_counter()-t0>1200 or engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30:
            raise RuntimeError("Frozen holdout acquisition resource limit")

    try:
        for tag, physical in states.items():
            saved = root/tag
            if saved.exists():
                jar = read(saved/"receipt.json")
                assert jar["CSI_sha256"]==digest(saved/"channel.npz")
                with np.load(saved/"channel.npz", allow_pickle=False) as f:
                    a = f["H"]
            else:
                config, s, _ = compact(cfg, physical, 4)
                if engine is None:
                    engine = NativeRT(config, check_budget=budget)
                    install_actor(engine, scene.vehicle, read(out/"materials.json"))
                engine.config = config
                tmp = root/f".{tag}-{os.getpid()}"
                jar, a = solve(engine, expand_parts(s, scene.vehicle, engine.actors),config,tmp,True,budget)
                write_json(tmp/"physical-state.json",physical)
                write_json(tmp/"receipt.json",jar)
                tmp.rename(saved)
            native, prediction = a[:, 0], pred[tag]
            x.append(native)
            y.append(prediction)
            nmse = float(np.sum(abs(native-prediction)**2)/np.sum(abs(native)**2))
            filt = (abs(native)>abs(native).max()*1e-4)&(abs(prediction)>abs(native).max()*1e-4)
            phase = float(np.quantile(abs(np.angle(prediction[filt]*native[filt].conj()))*180/np.pi,.95))
            score[tag] = dict(time_s=physical["timestamp"], CSI_NMSE=nmse, phase_P95_deg=phase,
                              native=deployed(native,native), deployed=deployed(native,prediction), raw=jar)
            print(tag, nmse, score[tag]["deployed"], flush=True)
        for d in decisions:
            names = d["arms"]
            chosen = score[names[d["selected"]]]
            rv = [score[k]["native"] for k in names]
            d.update(native_rates=rv, selected_deployed_rate=chosen["deployed"],
                     mechanical_regret=max(rv)-chosen["native"], beam_regret=chosen["native"]-chosen["deployed"],
                     overstatement=d["predicted_rate"][d["selected"]]-chosen["deployed"],
                     spearman=float(spearmanr(rv,d["predicted_rate"]).statistic),
                     kendall=float(kendalltau(rv,d["predicted_rate"]).statistic))
        temporal = None
        if mode=="route":
            dh = np.diff(x,axis=0)
            est = np.diff(y,axis=0)
            pwr = np.sum(abs(dh)**2,axis=(1,2,3))
            temporal = dict(adjacent_delta_nmse=np.sum(abs(est-dh)**2,axis=(1,2,3))/pwr.clip(1e-30),
                            delta_energy=pwr)
        write_json(root/"result.json",dict(cases=score, choices=decisions, temporal=temporal,
            seconds=perf_counter()-t0, cuda=cuda, native_before_predictions=0, normal_speed=True))
    finally:
        if engine:
            engine.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("plan", "route", "policy"))
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    if a.op=="plan":
        plan(a.out)
    else:
        capture(a.out,a.op)
