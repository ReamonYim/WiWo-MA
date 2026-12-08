"""Prepare and mechanically screen the first 504 original-RT corpus slots."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from nwt_corpus import Scenes, freeze
from nwt_native_results import load_json
from wiwo_ma.neural_sim_v3.native import digest, write_json
from wiwo_ma.platform.config import ROOT


def candidates(args):
    requested=args.groups
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        draft=Path(tmp)/"draft.json"
        freeze(SimpleNamespace(routes=args.routes,groups=requested,seed=args.seed,
                               scale=args.scale,out=draft))
        raw=load_json(draft)
    selected=raw["groups"]
    for split in raw["splits"]:
        members=[g for g in selected if g["split"]==split]
        if len(members)>=6:
            variant=next((g for g in members if g["cohort"]=="visibility_event"),members[0])
            base=deepcopy(variant)
            for order,(item,dt) in enumerate(zip(members[:3],(-45,0,45),strict=True)):
                item.update({k:v for k,v in deepcopy(base).items() if k!="id"})
                item.update(tick=max(36,base["witness"]["tick"]+dt),
                            event_episode=split+"-observed-track-triplet",
                            event_stage=("clear_before","blocked","clear_after")[order],
                            capture_policy="all",cohort="visibility_event",
                            amplitude_m=.0005,yaw_step_deg=.05)
            if args.scale=="reduced" and len(members)>=8:
                for item in members[4:6]:
                    loc=item["witness"]
                    center=(np.asarray(loc["tx_m"])+loc["rx_m"])*.5
                    normal=np.asarray(loc["tx_m"])-center
                    along=np.array([-normal[1],normal[0],0.])
                    along/=np.linalg.norm(along)
                    loc["rx_m"]=(center+1.3*normal+1.8*along).tolist()
                    item.update(tick=loc["tick"],cohort="reflection_geometry_probe",
                                capture_policy="all",amplitude_m=.0005,yaw_step_deg=.05)
    return raw


def prepare(args):
    plan=candidates(args)
    engine=Scenes(args.assets,args.scale)
    accepted=[]
    rejected=[]
    for item in plan["groups"]:
        try:
            cfg,states=engine.group(item)
        except (AssertionError, ValueError) as exc:
            rejected.append(dict(id=item["id"],message=str(exc),item=item))
            continue
        txports=len(states["control"][0]["tx_port_positions"])
        assert txports==(4 if args.scale=="reduced" else 64)
        rt=cfg["rt"]
        assert rt["samples_per_src"]==100_000 and rt["max_depth"]==3
        accepted.append(item)
        print(item["id"],item["cohort"],txports,flush=True)
    if rejected:
        write_json(args.out.with_suffix(".rejections.json"),rejected)
        raise RuntimeError("Plan has mechanically invalid candidates; preserve rejection evidence and choose a new seed or geometry")
    labels=sum(len(x["pair_members"]) for x in accepted)
    path_labels=sum(6 if x["capture_policy"]=="all" else 1 for x in accepted)
    intervals=[]
    block=8 if args.scale=="reduced" else 2
    for split in plan["splits"]:
        count=sum(x["split"]==split for x in accepted)
        for start in range(0,count,block):
            intervals.append(dict(split=split,start=start,count=min(block,count-start)))
    plan.update(groups=accepted,mechanical_preflight="all_frozen_candidates_replayed",
                expected_labels=labels,path_labeled_states=path_labels,proposed_shards=intervals,
                label_profile="Native Town02 V/V, LOS and specular depth 3, 100000 rays/source",
                native_status="prepared_not_executed",
                admission="Pending authorized GPU diagnostics and budget review")
    with args.out.open("x") as stream:
        json.dump(plan,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(f"{labels} prepared states, {path_labels} path exports, SHA256 {digest(args.out)}")


if __name__=="__main__":
    base=ROOT/"artifacts/neural_sim_v3"
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes",type=Path,default=base/"formal-analysis/route-preflight.json")
    parser.add_argument("--assets",type=Path,default=base/"town-assets")
    parser.add_argument("--scale",choices=("reduced","full64"),required=True)
    parser.add_argument("--groups",type=int,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    prepare(a)
