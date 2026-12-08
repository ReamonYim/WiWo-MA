"""Freeze new dynamic Full64 pairs and run the existing exact native acquisition."""

import argparse
from pathlib import Path

import numpy as np

from dcn2_capture import ATLAS, capture, make_states, physical_hash, read
from pnwo_cir_capture import STUDY
from pnwo_dynamic_corpus import ASSETS, DEFAULT_ROOT, DynamicScenes
from wiwo_ma.mechanics import euler_to_matrix
from wiwo_ma.neural_sim_v3.native import digest, write_json
from wiwo_ma.neural_sim_v3.vehicle import part_materials
from wiwo_ma.platform.config import ROOT, fingerprint

OUT = ROOT / "artifacts/neural_wireless_environment_v3"
OLD = ROOT / "artifacts/neural_wireless_environment_v2"
EVENTS = (
    ("train", 0, "pre_entry",  2, .017, -.012),
    ("train", 1, "pre_exit",   1, -.007, .018),
    ("train", 2, "pre_entry", -2, .004, .017),
    ("train", 3, "pre_entry",  2, -.014, .014),
    ("train", 0, "specular_birth", -2, -.029, .021),
    ("train", 1, "specular_birth", 2, .025, -.016),
    ("train", 2, "specular_birth", 1, -.019, -.028),
    ("train", 3, "specular_birth", 2, .015, -.013),
    ("train", 0, "pre_exit", -1, -.012, -.027),
    ("train", 1, "deep_block", 1, .028, .013),
    ("train", 2, "recovered", -1, .023, .022),
    ("train", 3, "pre_exit", -1, -.009, -.006),
    ("pose", 0, "recovered",  2, -.018, .013),
    ("pose", 3, "recovered",  2, .022, .011),
    ("region", 1, "pre_entry", 1, .079, -.039),
    ("region", 2, "pre_exit", -1, -.068, .058),
)


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out/"plan.json").exists():
        raise FileExistsError(out/"plan.json")
    src = STUDY/"plan.json"
    candidates = {g["id"]:g for g in read(src)["groups"] if g["split"] != "blind"}
    scene = DynamicScenes(ASSETS, "full64")
    groups = []
    for i,(fold,j,event,tick,x,y) in enumerate(EVENTS):
        item = dict(candidates[f"v3-{j:02d}-{event}"])
        item["tick"] += tick
        group=dict(group=f"cert-{i:02d}",number=i,fold=fold,lane=i%4,site=f"v3-{j:02d}",
                   item=item,shift_m=[x,y],base_mm=(i%7-3)*.91+.27,
                   base_yaw=(i%5-2)*.10+.047,sense=(-1)**(i//2))
        config,states=make_states(scene,group)
        group["config_sha256"]=fingerprint(config)
        group["states"]={arm:{str(a):physical_hash(state if a else dict(state,actors=[]))
                               for a in (0,1)} for arm,(state,_) in states.items()}
        groups.append(group)
        print(group["group"],fold,item["id"],flush=True)
    plan=dict(schema=ATLAS,study="dcnwfs-v3-certified",source_sha256=digest(src),source_path=str(src),
              groups=groups,arms=["control","micro","rotation","joint"],states=len(groups)*8,
              protocol=scene.base["rt"],radio=scene.base["radio"],blind_access=False)
    write_json(out/"materials.json",part_materials(read(ASSETS/"vehicle-receipt.json"),
                                                   plan["radio"]["carrier_hz"],"nominal"))
    write_json(out/"plan.json",plan)


def holdout_geometry(out):
    """Select a new route from original data using local mesh visibility, no CSI."""
    g = next(x for x in read(STUDY/"plan.json")["groups"] if x["id"]=="v3-00-pre_entry")
    site=dict(g)
    base=Path(g["route"])
    covered={x["route_sha256"] for x in read(STUDY/"plan.json")["groups"]}
    covered.update(r["item"]["route_sha256"] for r in read(DEFAULT_ROOT/"plan.json")["tasks"])
    covered.add(read(OLD/"long-plan.json")["item"]["route_sha256"])
    source=ROOT/"assets/town02/car_coordinate"
    alternatives=sorted(source.glob("*/"+base.parent.name+"/car*.csv"))
    scene=DynamicScenes(ASSETS,"full64")
    tx,rx=[np.asarray(g["witness"][k])[None] for k in ("tx_m","rx_m")]
    probes=[]
    for file in alternatives:
        key=digest(file)
        if key in covered:
            continue
        try:
            track=scene.track(str(file.relative_to(ROOT)),key)
        except ValueError:
            continue
        times=np.arange(1.,track.timestamps[-1]-.25,.025)
        occluded=[]
        for t in times:
            p,o,*_=track.pose(t)
            if scene.vehicle.blocked(tx,rx,dict(position_m=p,rotation_matrix=euler_to_matrix(o)))[0]:
                occluded.append(float(t))
        if occluded and max(occluded)-min(occluded)>.04:
            probes.append(dict(route=str(file.relative_to(ROOT)),route_sha256=key,near=occluded,
                               duration=float(track.timestamps[-1])))
    if not probes:
        raise RuntimeError("No genuinely new route crosses the witness")
    best=min(probes,key=lambda row:(abs(len(row["near"])-10),row["route"]))
    site.update(route=best["route"],route_sha256=best["route_sha256"],route_id="dcn3-frozen-independent")
    times=np.linspace(.9,np.floor(best["duration"]*10)/10-.1,6)
    lo,hi=best["near"][0],best["near"][-1]
    times=np.unique(np.round(np.r_[times,lo-.04,lo+.02,hi-.02,hi+.04],2))
    write_json(out/"holdout-plan.json",dict(item=site,ticks=(times*100).round().astype(int),
                                           route_probe_count=len(probes),occluded_witness=best["near"],
                                           train_site="v3-00",uses_csi_for_selection=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("freeze","capture","holdout"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--lane",type=int,choices=range(4))
    a=p.parse_args()
    if a.op=="freeze":
        freeze(a.out)
    elif a.op=="capture":
        capture(a.out,a.lane)
    else:
        holdout_geometry(a.out)


if __name__=="__main__":
    main()
