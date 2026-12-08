"""Freeze real Full64 controls, trajectories and state space for the simulator."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from dcn2_capture import physical_hash
from dcn4_city import ROOT, digest, read, write_json
from dcn4_mechanics import MobilityWorld
from pnwo_cir_capture import STUDY
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from wiwo_ma.platform.config import mechanical_axes, validate
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.storage import encode

OUT = ROOT/"artifacts/scene_specific_action_evolution_v1"
V4 = ROOT/"artifacts/neural_wireless_environment_v4"
STEP = .01
KINDS = ("translation", "rotation", "joint", "vehicle", "user", "multi", "vehicle_mechanical", "vehicle_user", "all")
EPISODES = [
    *(("train", k, 24) for k in [*KINDS, "translation", "rotation", "joint"]),
    ("validation", "translation", 24), ("validation", "rotation", 24), ("validation", "all", 24),
    ("test", "all", 101), ("test", "rotation", 27), ("test", "translation", 24),
]


class FixedTrack:
    def __init__(self, track, time):
        self.sample = track.pose(time)
        self.timestamps = track.timestamps

    def pose(self, time):
        position, angles, velocity, angular_velocity = self.sample
        return position, angles, np.zeros_like(velocity), np.zeros_like(angular_velocity)


def world_for(spec):
    scene = DynamicScenes(ASSETS, "full64")
    config = scene.configuration(spec["item"])
    if spec["vehicle_frozen"]:
        scene.vehicle.track = FixedTrack(scene.vehicle.track, spec["start_tick"]*STEP)
    if spec["receiver_motion"]:
        stop = config["timing"]["duration_s"]
        for i, magnitude in enumerate((.032,.046,.026)):
            user = config["users"][i]
            p = np.asarray(user["position_m"])
            variant = spec["phase"]*i/12
            movement = magnitude * np.array([np.sin(variant), np.cos(variant), 0.])
            user["trajectory"] = [
                dict(time_s=float(t), position_m=(p+q*movement).tolist(), orientation_deg=user["orientation_deg"])
                for t,q in zip(np.linspace(0.,stop,5), (0.,1.,0.,-1.,0.), strict=True)
            ]
    cfg = validate(config)
    return scene, cfg, MobilityWorld(cfg, scene.vehicle)


def targets(cfg, spec, tick, *, branch=None):
    kind = spec["kind"]
    number = spec["number"]
    if kind in ("vehicle", "vehicle_user", "user") and branch is None:
        return []
    base, = cfg["base_stations"]
    indices = ((1,6,10,15), (2,5,9,13), (0,4,8,12), (3,7,11,14))[number % 4]
    if kind in ("translation", "rotation") and branch is None:
        indices = indices[:1]
    result = []
    for j in indices:
        p = base["panels"][j]
        t_axes, r_axes = mechanical_axes(p["mechanics"])
        dt = np.zeros(3)
        dr = np.zeros(3)
        frequency = tick*.096 + spec["phase"] + .59*j
        growth = spec["motion_scale"]
        if kind != "rotation" or branch is not None:
            for order, axis in enumerate(t_axes):
                dt[axis] = growth * .059 * np.sin(frequency+.87*order) / max(len(t_axes), 1)**.5
        if kind != "translation" or branch is not None:
            for order, axis in enumerate(r_axes):
                dr[axis] = growth * .090 * np.cos(.82*frequency+order) / max(len(r_axes), 1)**.5
        if branch is not None:
            dt *= branch
            dr *= branch
        result.append(constrained_target(cfg, base["id"], p["id"], dt, dr))
    return result


def freeze(out):
    target = out/"scenario-domain.json"
    if target.exists():
        raise FileExistsError(target)
    out.mkdir(parents=True, exist_ok=True)
    folder = out/"plans"
    folder.mkdir(exist_ok=True)
    study = read(STUDY/"plan.json")
    presets = {g["id"]:g for g in study["groups"]
               if g["id"].startswith("v3-00-") and g["split"]!="blind"}
    assert presets
    specs = []
    seen = set()
    for n,(fold,kind,count) in enumerate(EPISODES):
        item = deepcopy(presets["v3-00-pre_entry"])
        # Keep the same site, base station, layout and original scene route.
        # Place dynamic windows around entry, block and exit on this route.
        witness = ("pre_entry", "deep_block", "recovered")
        around = presets[f"v3-00-{witness[n%3]}"]["tick"]
        start = around-10+((n//3)%4)*17
        if count==101:
            start = presets["v3-00-pre_entry"]["tick"]-22
        spec = dict(id=f"episode-{n:02d}", number=n, split=fold, kind=kind, count=count,
                    start_tick=start, item=item, phase=.29*n+.13,
                    motion_scale=(.10,.25,.55,.95)[(n//2)%4],
                    vehicle_frozen=kind in ("translation","rotation","joint","multi","user"),
                    receiver_motion=kind in ("user","vehicle_user","all"))
        _, config, world = world_for(spec)
        lead = (start//10-9)*10
        world.advance_to(lead*STEP)
        primes = targets(config,spec,lead)
        world.apply(primes, start*STEP)
        initial = world.snapshot()
        rows = []
        for j in range(count):
            tick = start+j
            # The controller schedules the command on its 100 ms grid.
            command = targets(config,spec,tick) if j and (tick-1)%10==0 else []
            physical = world.apply(command,tick*STEP) if j else world.state()
            key = physical_hash(physical)
            rows.append(dict(step=j, tick=tick, physical=physical,
                             controller=encode(world.snapshot()), command=command, state_sha256=key))
            seen.add(key)
        branches = []
        if fold=="test" and kind=="all":
            for j,v in enumerate((0.,-1.,.50,1.)):
                world.restore(initial)
                commands = [] if v==0 else targets(config,spec,start,branch=v)
                final = world.apply(commands,(start+40)*STEP)
                branches.append(dict(step=j+count,tick=start+40,physical=final,
                     controller=encode(world.snapshot()),command=commands,state_sha256=physical_hash(final)))
        write_json(folder/f"{spec['id']}.json",dict(spec=spec, config=config, frames=rows, branches=branches))
        spec.update(plan_sha256=digest(folder/f"{spec['id']}.json"), branch_count=len(branches), lane=n%4)
        specs.append(spec)
        print(spec["id"],fold,kind,count,start,flush=True)
    cfg = read(folder/"episode-00.json")["config"]
    tx = cfg["base_stations"][0]
    out_data = dict(scene=cfg["scene"], radio=cfg["radio"], rt=cfg["rt"], base_station=tx,
        panel_reachable_envelope=[dict(id=p["id"], mechanics=p["mechanics"], axes=mechanical_axes(p["mechanics"])) for p in tx["panels"]],
        users=cfg["users"], vehicle_asset_sha256=digest(ASSETS/"vehicle-receipt.json"),
        route=specs[0]["item"]["route"], route_sha256=specs[0]["item"]["route_sha256"],
        fit_domain_scope="One Town02 site. The real mechanical limits define admissibility; only the sampled subset is validated.",
        users_defined_motion_m=[.032,.046,.026], user_motion="Three bounded-quintic moving receivers; all other receivers fixed.",
        state="Full checkpoint (controllers, queued commands, poses and velocities), physical radio endpoints, Actor, time.",
        commands="Validated target_pose in BS-local coordinates composed from nominal displacement/SO(3); original velocity, hold and safety APIs unchanged. Corpus uses targets and hold.",
        timing=dict(**cfg["timing"], accelerator_query_dt_s=STEP, branch_horizon_s=.4),
        path_model="No native geometry for mechanical panels or arms. Each panel occupies a single four-source SDK chunk.",
        episodes=specs, physical_hashes=len(seen), capture_source=digest(STUDY/"plan.json"),
        calibration_receipt=digest(V4/"study-receipt.json"))
    write_json(target,out_data)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    freeze(p.parse_args().out)
