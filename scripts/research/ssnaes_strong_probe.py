"""Replay a legal cert-15 microtrajectory at paired native budgets."""

import argparse
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np

from dcn2_capture import make_states, physical_hash, smoke_admission
from dcn4_city import V3, digest, read, write_json
from dcn4_mechanics import MobilityWorld
from dcn4_multiplicity import ordered_actor, summarize
from nwt_cost_probe import solve
from nwt_native_support import SpecularFaces
from pnwo_cir_capture import compact
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from pnwo_dynamic_dataset import DEFAULT_HIT
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import reconstruct
from ssnaes_domain import FixedTrack, OUT, STEP, V4
from wiwo_ma.neural_sim_v3.native import audit_host, initialize_cuda
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import frequency_offsets
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target


WITNESS = "nwt_vehicle_MI_NissanBodyWork2"
SAMPLES = (0,7,10,15,20)


def trajectory():
    claim = next(p for p in read(V3 / "plan.json")["groups"] if p["group"] == "cert-15")
    scene = DynamicScenes(ASSETS,"full64")
    config, states = make_states(scene,claim)
    control, setup = states["control"]
    tick = claim["item"]["tick"]
    stop = tick*STEP
    scene.vehicle.track = FixedTrack(scene.vehicle.track,stop)
    world = MobilityWorld(config,scene.vehicle)
    world.advance_to((tick-75)*STEP)
    initial = world.apply(setup,stop)
    for k in ("tx_port_positions","tx_port_orientations_rad","rx_port_positions","rx_port_orientations_rad"):
        np.testing.assert_array_equal(initial[k],control[k])
    for k in ("position_m","rotation_matrix"):
        np.testing.assert_array_equal(initial["actors"][0][k],control["actors"][0][k])
    bs, = config["base_stations"]
    panel = bs["panels"][14]
    dx = claim["base_mm"]*.001+299792458./config["radio"]["carrier_hz"]/32.
    command = constrained_target(config,bs["id"],panel["id"],[dx,0,0],[0,0,np.deg2rad(claim["base_yaw"])])
    frames={0:initial}
    for j in range(1,max(SAMPLES)+1):
        frame=world.apply([command] if j==1 else [],(tick+j)*STEP)
        if j in SAMPLES:
            frames[j]=frame
    return scene,config,frames,command


def capture(root,budget):
    scene,cfg,frames,command = trajectory()
    cfg["rt"]["samples_per_src"] = budget
    root = root / str(budget)
    root.mkdir(parents=True,exist_ok=True)
    proof = root / "plan.json"
    plan = dict(command=command,physical_hashes={str(i):physical_hash(s) for i,s in frames.items()},
                step_s=STEP,budget=budget)
    if proof.exists():
        assert plan == read(proof)
    else:
        write_json(proof,plan)
    guard = smoke_admission()
    runtime = audit_host()
    assert runtime["runtime_versions"] == guard["versions"]
    initialize_cuda(runtime)
    started=perf_counter()
    engine=None

    def limit():
        if perf_counter()-started>380 or engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>24*2**30:
            raise RuntimeError("Strong-Actor paired reference resource limit")

    try:
        materials=part_materials(read(ASSETS/"vehicle-receipt.json"),cfg["radio"]["carrier_hz"],"nominal")
        for i,state in frames.items():
            if i==0:
                continue
            dst=root/f"step-{i:02d}"
            expected=plan["physical_hashes"][str(i)]
            if dst.exists():
                row=read(dst/"receipt.json")
                assert row["physical_sha256"]==expected and digest(dst/"channel.npz")==row["CSI_sha256"]
                for file,p in row["paths"].items():
                    assert digest(dst/file)==p["sha256"]
                continue
            settings,packed,_=compact(cfg,state,4)
            if engine is None:
                engine=NativeRT(settings,check_budget=limit)
                install_actor(engine,scene.vehicle,materials)
            engine.config=settings
            tmp=root/f".step-{i:02d}-{time_ns()}"
            row,_=solve(engine,expand_parts(packed,scene.vehicle,engine.actors),settings,tmp,True,limit)
            write_json(tmp/"receipt.json",dict(row,physical_sha256=expected,plan_sha256=digest(proof),budget=budget))
            write_json(tmp/"physical-state.json",state)
            tmp.rename(dst)
            print(budget,i,row["solve_wall_s"],flush=True)
    finally:
        if engine:
            engine.close()


def compare(root):
    target=root/"result.json"
    if target.exists():
        raise FileExistsError(target)
    _,cfg,frames,_=trajectory()
    catalog=SpecularFaces(cfg,ASSETS)
    mesh=Mesh(cfg,FirstHit(DEFAULT_HIT),"full64")
    keys=[((1,0,t),((WITNESS,4156,1),)) for t in (57,59)]
    baselines=(V3/"native/lane-3/cert-15-control-1",V4/"probe-200k/cert-15/control")
    outputs=[]
    start=np.array(frames[0]["tx_port_positions"])
    for i in SAMPLES:
        finite=reconstruct(keys,frames[i],cfg,catalog,mesh,frequency_offsets(cfg))
        pairs=baselines if i==0 else tuple(root / str(b) / f"step-{i:02d}" for b in (100000,200000))
        channels=[]
        groups=[]
        for folder in pairs:
            saved = folder/"physical-state.json"
            if saved.exists():
                physical = read(saved)
            else:
                assert i == 0 and folder == baselines[1]
                original = baselines[0]/"physical-state.json"
                receipt = read(folder/"receipt.json")
                physical = read(original)
                assert digest(baselines[0]/"channel.npz") == receipt["original_sha256"]
                assert physical_hash(physical) == receipt["target_physical_hash"]
            for key in ("tx_port_positions", "tx_port_orientations_rad", "rx_port_positions", "rx_port_orientations_rad"):
                np.testing.assert_array_equal(physical[key],frames[i][key])
            raw=ordered_actor(folder)
            with np.load(folder/"channel.npz",allow_pickle=False) as h:
                channels.append(h["H"])
            group = {}
            for t in (57,59):
                modes = raw[(1,t,WITNESS,4156)]
                group[str(t)] = dict(summarize(modes),coherent_phase_rad=float(np.angle(sum(m[0] for m in modes)))) if modes else None
            groups.append(group)
        differences=channels[1]-channels[0]
        if i==0:
            reset=channels
        d0,d1=(h-h0 for h,h0 in zip(channels,reset,strict=True))
        outputs.append(dict(step=i, TX_max_shift_m=float(np.linalg.norm(frames[i]["tx_port_positions"]-start,axis=-1).max()),
                            record_100k=groups[0],record_200k=groups[1],
                            certified={str(k[0][-1]):dict(amplitude=float(abs(v["coeff"])),length_m=v["length"],
                                             phase_rad=float(np.angle(v["coeff"]))) for k,v in finite.items()},
                            CSI_budget_NMSE=float((abs(differences)**2).sum()/(abs(channels[0])**2).sum()),
                            delta_budget_nmse=float((abs(d1-d0)**2).sum()/max(1e-30,float((abs(d0)**2).sum()))),
                            delta_raw100_energy=float((abs(d0)**2).sum())))
    write_json(target,dict(scope="Actor position and orientation and all UE endpoints frozen. Panel 14 only; exact 10 ms mechanical steps.",
                          rows=outputs,new_native_solves=2*(len(SAMPLES)-1),initial_native_labels_reused=True))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("capture","compare"))
    p.add_argument("--budget",type=int,choices=(100000,200000))
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    root=a.out/"strong-actor-probe"
    if a.op=="capture":
        if a.budget is None:
            p.error("capture requires --budget")
        capture(root,a.budget)
    else:
        compare(root)
