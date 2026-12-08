"""Deterministic grouped interventions for the finite reflector benchmark."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import hashlib
import json
import platform

import h5py
import numpy as np
import resource
from scipy.stats import qmc

from wiwo_ma.platform.config import ROOT, load, validate
from wiwo_ma.platform.physics import PhysicalWorld
from wiwo_ma.platform.storage import plain
from .operators import PhysicalOperators


SCHEMA = "wiwo-ac-nes-pilot-v1"
LABELS = ("sionna_cpu","image_reference")
ACTIONS = ("control","mm_translation","cm_translation","small_rotation","larger_rotation","mixed_or_joint")


def settings(path):
    return json.loads(Path(path).read_text())


def group_specs(spec):
    count = sum(spec["groups"].values())
    rng = np.random.default_rng(spec["seed"])
    sobol = qmc.Sobol(d=9,scramble=True,seed=spec["seed"]).random_base2(int(np.ceil(np.log2(count))))
    row = 0
    for split,n in spec["groups"].items():
        for local in range(n):
            method = ("uniform","sobol","event_focused")[local%3]
            x = rng.random(9) if method=="uniform" else sobol[row]
            yield row,split,local,method,x
            row += 1


def group_config(spec,split,local,method,x):
    config = load(ROOT/"configs/platform/reflector.json")
    config["actions"] = []
    config["timing"].update(mechanics_dt_s=.01,control_dt_s=.05,csi_dt_s=.05,duration_s=2.)
    radio = config["radio"]
    radio.update(tx_polarization="VH",rx_polarization="cross",
                 num_subcarriers=spec["subcarriers"],subcarrier_spacing_hz=spec["spacing_hz"],
                 bandwidth_hz=spec["subcarriers"]*spec["spacing_hz"])
    config["rt"].update(max_depth=spec["depth"],max_num_paths_per_src=10000,
                       samples_per_src=spec["samples_per_src"],max_display_paths=0)
    bs = config["base_stations"][0]
    panel = bs["panels"][0]
    panel["array"].update(kind="ULA",rows=1,cols=2)
    second = deepcopy(panel)
    second["id"] = "panel1"
    # A disjoint initial Y interval separates held-out pose groups.
    pose_shift = x[0]*.06-.03 if split!="test_pose" else .10+x[0]*.025
    for i,p in enumerate((panel,second)):
        y = (-.35 if i==0 else .35)+pose_shift
        p["position_m"] = [0.,y,0.]
        p["orientation_deg"] = [8*x[1]-4.,0.,0.]
        p["mechanics"].update(workspace_min_m=[-.2,y-.14,-.2],workspace_max_m=[.2,y+.14,.2])
    bs["panels"] = [panel,second]
    ue = config["users"][0]
    another = deepcopy(ue)
    another["id"] = "ue1"
    another["array"].update(kind="ULA",rows=1,cols=2)
    for i,u in enumerate((ue,another)):
        offset = (x[2]*1.1 if split!="test_ue" else 1.55+x[2]*.55)
        begin = [4.1+offset+.7*i,.35+x[3]*.8-.95*i,1.48+.18*i]
        move = (-.5 if split=="test_trajectory" else .2)*(1+x[4])
        end = [begin[0]+move,begin[1]+.45*(x[5]-.5),begin[2]]
        u["position_m"] = begin
        u["trajectory"] = [dict(time_s=t,position_m=p,orientation_deg=[0.,0.,0.])
                           for t,p in [(0.,begin),(1.8,end)]]
    config["users"] = [ue,another]
    actor = config["actors"][0]
    actor["size_m"] = [.55,.72,2.4]
    cross = -.75+1.9*x[6]
    if method=="event_focused" or split=="test_blockage":
        cross = .20 + .16*(x[6]-.5) + (.22 if split=="test_blockage" else 0.)
    begin = [2.1+x[7]*.22,cross-.44,1.2]
    direction = -1 if split=="test_trajectory" else 1
    end = [begin[0]+.15, cross+.57*direction,1.2]
    yaw = (15 if split=="test_blockage" else -5)+20*x[8]
    actor["position_m"] = begin
    actor["orientation_deg"] = [yaw,0.,0.]
    actor["trajectory"] = [dict(time_s=t,position_m=p,orientation_deg=[yaw+j*8.,0.,0.])
                           for j,(t,p) in enumerate([(0.,begin),(1.6,end)])]
    return validate(config)


def action_set(config,split,local):
    panel = config["base_stations"][0]["panels"][local%2]
    other = config["base_stations"][0]["panels"][1-local%2]
    sign = (-1)**((local//2)%2)
    unseen = split=="test_action"
    moves = (.0023,.022) if unseen else (.001,.012)
    angles = (.16,3.2) if unseen else (.06,1.4)

    def target(p,position=(0.,0.,0.),yaw=0.):
        return dict(type="target_pose",bs_id="bs0",panel_id=p["id"],frame="bs_local",
                    position_m=(np.asarray(p["position_m"])+position).tolist(),
                    orientation_deg=(np.asarray(p["orientation_deg"])+[yaw,0.,0.]).tolist())

    axis = np.array([0.,1.,.15]) if unseen else np.array([1.,0.,0.])
    mixed = [target(panel,[sign*.008,0.,0.],sign*.8)]
    if split=="test_joint":
        mixed.append(target(other,[0.,-sign*.008,0.],sign*1.1))
    return [[],[target(panel,axis*sign*moves[0])],[target(panel,axis*sign*moves[1])],
            [target(panel,yaw=sign*angles[0])],[target(panel,yaw=sign*angles[1])],mixed]


def branch_states(config,actions,duration):
    world = PhysicalWorld(config)
    initial = world.snapshot()
    for action in actions:
        start = perf_counter()
        world.restore(initial)
        if action:
            world.submit_many(action)
        state = world.advance_to(duration)
        if action and not all(p["completed"] for p in state["mechanics"]):
            raise ValueError("Sampling horizon failed to settle a candidate action")
        yield state,perf_counter()-start


def generate(spec_path,output,label_source):
    spec = settings(spec_path)
    if label_source not in LABELS:
        raise ValueError("Unknown label generator")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary = output.with_suffix(".partial.h5")
    elapsed = perf_counter()
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    with h5py.File(temporary,"x") as f:
        f.attrs.update(schema=SCHEMA,label_source=label_source,complete=False,
                       spec_json=json.dumps(spec,sort_keys=True),host=platform.machine())
        for i,split,local,method,x in group_specs(spec):
            config = group_config(spec,split,local,method,x)
            actions = action_set(config,split,local)
            if label_source=="sionna_cpu":
                from .oracle import SionnaCPUOracle
                oracle = SionnaCPUOracle(config)
            else:
                oracle = PhysicalOperators(config)
            group = f.create_group(f"{i:04d}")
            group.attrs.update(split=split,method=method,config=json.dumps(config),
                               actions=json.dumps(actions),action_names=json.dumps(ACTIONS))
            states,labels,masks,evidence,timing = [],[],[],[],[]
            for state,mechanics in branch_states(config,actions,spec["duration_s"]):
                start = perf_counter()
                if label_source=="sionna_cpu":
                    H,mask,paths,stages = oracle.solve(state)
                else:
                    p = oracle.prepare(state,maximum_order=spec["depth"],exhaustive=True)
                    H,mask = p.assemble(oracle.bases(p).sum(1)),p.mask()
                    paths = dict(geometric_los=p.los.tolist(),
                                 paths_by_order={str(n):int(np.sum((p.orders==n)&(abs(p.gains)>0)))
                                                 for n in range(spec["depth"]+1)})
                    stages = dict(total=perf_counter()-start,geometry_update=p.geometry_seconds)
                labels.append(H)
                masks.append(mask)
                states.append(json.dumps(plain(state),separators=(",",":")))
                evidence.append(json.dumps(paths))
                timing.append(dict(mechanics=mechanics,**stages))
            group.create_dataset("H",data=np.asarray(labels,np.complex64),compression="lzf")
            group.create_dataset("rx_valid",data=masks)
            for key,values in (("state",states),("path_summary",evidence),("timing",[json.dumps(t) for t in timing])):
                group.create_dataset(key,data=np.asarray(values,dtype=h5py.string_dtype()),compression="lzf")
            peak_rss = max(peak_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
            f.flush()
            if i%8==0:
                print(f"group {i} {split}, {perf_counter()-elapsed:.1f}s",flush=True)
        f.attrs.update(complete=True,generation_seconds=perf_counter()-elapsed,peak_sampled_rss_bytes=peak_rss)
    temporary.replace(output)
    print(json.dumps(dict(dataset=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                          bytes=output.stat().st_size)),flush=True)
