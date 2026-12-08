"""Create paired, nested field assets and independent actor-local certificates."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_data import joined
from dcn3_capture import OLD,OUT,read
from dcn3_cert import Certifier
from dcn3_raw import native_first_actor
from dcn_data import Planes,atlas,read_capture
from wiwo_ma.neural_sim_v3.native import digest,write_json


def compile_data(out,bins):
    target=out/"dataset"
    if (target/"manifest.json").exists():
        raise FileExistsError(target/"manifest.json")
    target.mkdir(exist_ok=True)
    start=perf_counter()
    histories=list(joined(OLD,{"train"}))
    fresh=list(joined(out,{"train","pose","region"}))
    groups=histories+fresh
    config=groups[0][1][0][-1]
    carrier=config["radio"]["carrier_hz"]
    catalog=Planes(config)
    models=Certifier()
    packs={}
    refs=[]
    for group,rows in groups:
        values=[]
        train=group["fold"]=="train"
        for p,s,r,c in rows:
            assert c["radio"]==config["radio"] and c["rt"]==config["rt"]
            frame=read_capture(p,s,catalog,carrier,modes=train)
            assert frame["cfr_audit"]<1.e-11
            frame["csi_sha256"]=r["CSI_sha256"]
            frame["first_actor"]=native_first_actor(p,frame["offsets"]) if r["actor"] else np.zeros_like(frame["H"])
            values.append(frame)
        n=group["group"]
        packed={k:np.stack([x["inputs"][k] for x in values]) for k in values[0]["inputs"]}
        packed.update({k:np.stack([x[k] for x in values]) for k in ("H","actor_H","first_actor","los","actor_mask")})
        packed["offsets"]=values[0]["offsets"]
        cut=target/f"{n}.npz"
        np.savez_compressed(cut,**packed)
        pack_ref=dict(group=n,site=group["site"],fold=group["fold"],event=group["item"]["event"],
                    t=group["item"]["tick"]/100,file=cut.name,sha256=digest(cut),
                    native_csi_sha256=[x["csi_sha256"] for x in values],
                    cfr_nmse_max=max(x["cfr_audit"] for x in values),
                    novel=n.startswith("cert-"))
        refs.append(pack_ref)
        packs[n]=group,values
        print("pack",n,group["fold"],flush=True)
    variants={}
    train=[g for g,rows in groups if g["fold"]=="train"]
    for count in (10,16,22):
        chosen=train[:count]
        nested={}
        for site in sorted({g["site"] for g in chosen}):
            subset=[g for g in chosen if g["site"]==site]
            rows=[x for g in subset for x in packs[g["group"]][1]]
            data,vocabulary=atlas(rows,catalog,True,bins)
            dest=target/f"atlas-{count}-{site}.npz"
            np.savez_compressed(dest,**data)
            meta=dict(atlas=dest.name,sha256=digest(dest),groups=[],certificates={},
                      actor_slots=int((data["kind"]>0).sum()))
            for g in [*subset,*[g for g,_ in fresh if g["site"]==site and g["fold"]!="train"]]:
                group=g["group"]
                frames=packs[group][1]
                poses={k:np.stack([x["inputs"][k] for x in frames]) for k in frames[0]["inputs"]}
                cert=models.packet(poses,data)
                row=target/f"cert-{count}-{group}.npz"
                np.savez_compressed(row,**cert)
                meta["certificates"][group]=dict(file=row.name,sha256=digest(row),scope="Actor triangle mesh, open segment and local surface support only.")
                if g in subset:
                    m=np.zeros((8,40,64,bins+1),np.complex64)
                    for i,line in enumerate(frames):
                        for (u,x,o),c in line["fields"].items():
                            j=vocabulary.get((u,x//4,o))
                            if j is not None:
                                m[i,u,x,j]+=c
                    save=target/f"modal-{count}-{group}.npz"
                    np.savez_compressed(save,modal=m)
                    meta["groups"].append(dict(group=group,modal=save.name,sha256=digest(save)))
            nested[site]=meta
        variants[str(count)]=nested
    write_json(target/"manifest.json",dict(carrier_hz=carrier,radio=config["radio"],rt=config["rt"],bins=bins,
              new_plan=digest(out/"plan.json"),historical_plan=digest(OLD/"plan.json"),
              groups=refs,variants=variants,split_counts=dict(Counter(x["fold"] for x in refs)),
              seconds=perf_counter()-start,scope="V2 training only plus new compartmented groups. All training and evaluation retain immutable raw field identities; independent local mesh certificates do not add global paths."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--bins",type=int,default=8)
    a=p.parse_args();compile_data(a.out,a.bins)
