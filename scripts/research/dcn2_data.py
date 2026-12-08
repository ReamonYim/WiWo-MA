"""Compile scene-specific training banks from complete frozen on/off pairs."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn_capture import read, verify
from dcn_data import Planes, atlas, read_capture
from dcn2_capture import ARMS, OUT
from wiwo_ma.neural_sim_v3.native import digest, write_json


def joined(out, requested):
    plan=read(out/"plan.json")
    key=digest(out/"plan.json")
    for group in plan["groups"]:
        if group["fold"] not in requested:
            continue
        rows=[]
        for actor in (0,1):
            for arm in ARMS:
                p=out/"native"/f"lane-{group['lane']}"/f"{group['group']}-{arm}-{actor}"
                receipt=read(p/"receipt.json")
                verify(p,receipt,group["states"][arm][str(actor)],key)
                config=read(p/"native-config.json")
                assert receipt["materials_sha256"]==digest(out/"materials.json")
                s=read(p/"physical-state.json")
                assert bool(s["actors"])==bool(actor)
                rows.append((p,s,receipt,config))
        for j in range(4):
            off,on=rows[j][1],rows[j+4][1]
            assert dict(on,actors=[])==off
            assert rows[j][3]==rows[j+4][3]
        yield group,rows


def compile_data(out, bins=8):
    target=out/"dataset"
    if target.exists():
        raise FileExistsError(target)
    target.mkdir()
    start=perf_counter()
    groups=list(joined(out,{"train","pose","region","route"}))
    cfg=groups[0][1][0][-1]
    carrier=cfg["radio"]["carrier_hz"]
    catalog=Planes(cfg)
    records=[]
    for group,rows in groups:
        values=[]
        train=group["fold"]=="train"
        for p,s,r,c in rows:
            assert cfg["radio"]==c["radio"] and cfg["rt"]==c["rt"]
            frame=read_capture(p,s,catalog,carrier,modes=train)
            assert frame["cfr_audit"] < 1e-11
            frame["csi_sha256"]=r["CSI_sha256"]
            values.append(frame)
        label=group["group"]
        # Arrays used only to evaluate. Labels outside training never construct an atlas.
        packed={k:np.stack([x["inputs"][k] for x in values]) for k in values[0]["inputs"]}
        packed.update({k:np.stack([x[k] for x in values]) for k in ("H","actor_H","los","actor_mask")})
        packed["offsets"]=values[0]["offsets"]
        file=target/f"{label}.npz"
        np.savez_compressed(file,**packed)
        records.append(dict(group=label,site=group["site"],fold=group["fold"],event=group["item"]["event"],
                            t=group["item"]["tick"]/100, file=file.name,sha256=digest(file),
                            native_csi_sha256=[v["csi_sha256"] for v in values],
                            cfr_nmse_max=max(v["cfr_audit"] for v in values),
                            actor_orders=[v["actor_orders"] for v in values[4:]],
                            camera_shift_m=group["shift_m"]))
        if train:
            # Native modal tensors are generated below per nested training split.
            group["frames"]=values
        print(label,group["fold"],flush=True)
    variants={}
    for count in (4,7,10):
        ng=[g for g,_ in groups if g["fold"]=="train"][:count]
        assert len(ng)==count
        nested={}
        for site in sorted({g["site"] for g in ng}):
            subset=[g for g in ng if g["site"]==site]
            frames=[f for g in subset for f in g["frames"]]
            params,lookup=atlas(frames,catalog,True,bins)
            dest=target/f"atlas-{count}-{site}.npz"
            np.savez_compressed(dest,**params)
            spans=dict(atlas=dest.name,sha256=digest(dest),groups=[],actor_slots=int((params["kind"]>0).sum()))
            for group in subset:
                moments=np.zeros((8,40,64,bins+1),np.complex64)
                for i,frame in enumerate(group["frames"]):
                    for (u,x,k),c in frame["fields"].items():
                        idx=lookup.get((u,x//4,k))
                        if idx is not None:
                            moments[i,u,x,idx]+=c
                dest=target/f"modal-{count}-{group['group']}.npz"
                np.savez_compressed(dest,modal=moments)
                spans["groups"].append(dict(group=group["group"],modal=dest.name,sha256=digest(dest)))
            nested[site]=spans
        variants[str(count)]=nested
    write_json(target/"manifest.json",dict(carrier_hz=carrier,radio=cfg["radio"],rt=cfg["rt"],bins=bins,
               native_plan_sha256=digest(out/"plan.json"),variants=variants,groups=records,
               split_counts=dict(Counter(x["fold"] for x in records)),
               seconds=perf_counter()-start,scope="Evaluation labels are kept in separate group files. Atlas compilation and fit use only training groups; evaluation workers open score labels after model freeze."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--bins",type=int,default=8)
    a=p.parse_args()
    compile_data(a.out,a.bins)
