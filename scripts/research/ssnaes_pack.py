"""Pack immutable native sequences and an initial-only exact plane book."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_mechanics import packet_rows
from dcn4_city import digest, read, write_json
from dcn_data import Planes
from ssnaes_capture import verified
from ssnaes_domain import OUT


def files(out, label):
    result = {}
    for p in (out/"native").glob(f"lane-*/{label}/*/receipt.json"):
        assert p.parent.name not in result, p
        result[p.parent.name] = p.parent
    return result


def init_book(path, geometry, modes=4):
    groups = defaultdict(dict)
    for p in sorted(path.glob("paths-*.npz")):
        with np.load(p,allow_pickle=False) as f:
            names = json.loads(str(f["object_map_json"]))
            for i,(user,tx) in enumerate(zip(f["user"],f["tx_port"],strict=True)):
                depth = int((f["interaction_types"][i]>0).sum())
                chain = tuple(geometry.key(names[str(int(obj))],int(prim))
                              for obj,prim in zip(f["object_ids"][i,:depth],f["primitive_ids"][i,:depth],strict=True))
                if None in chain:
                    continue
                previous = groups[int(user),int(tx)].get(chain, (0.+0j,float(f["delay_s"][i])))
                groups[int(user),int(tx)][chain] = (previous[0]+complex(f["coefficient"][i]),previous[1])
    shape = (40,64,modes)
    normal = np.zeros((*shape,3,3))
    offset = np.zeros((*shape,3))
    material = np.zeros((*shape,3,4))
    material[...,0]=1.
    active = np.zeros((*shape,3),dtype=bool)
    moving = active.copy()
    occupied = np.zeros(shape,dtype=bool)
    kind = np.zeros(shape,dtype=np.int64)
    coeff = np.zeros(shape,dtype=np.complex64)
    tau = np.zeros(shape)
    for indices, rows in groups.items():
        for j,(chain,(c,d)) in enumerate(sorted(rows.items(),key=lambda x:-abs(x[1][0]))[:modes]):
            ix = (*indices,j)
            for k,item in enumerate(chain):
                n,d0,law,move = geometry.geometry[item]
                normal[*ix,k,:] = n
                offset[*ix,k] = d0
                material[*ix,k,:] = law
                active[*ix,k] = True
                moving[*ix,k] = move
            kind[ix] = int(moving[ix].any())
            occupied[ix], coeff[ix], tau[ix] = True,c,d
    return dict(normal=normal,offset=offset,material=material,active=active,moving=moving,
                occupied=occupied,kind=kind,coeff=coeff,tau=tau)


def build(out, subset=None):
    started = perf_counter()
    folder = out/"dataset"
    folder.mkdir(exist_ok=True)
    domain = read(out/"scenario-domain.json")
    result=[]
    for s in domain["episodes"]:
        label = s["id"]
        if subset is not None and label != subset:
            continue
        claim = folder/f"{label}.json"
        if claim.exists():
            result.append(read(claim))
            continue
        plan = out/"plans"/f"{label}.json"
        assert digest(plan)==s["plan_sha256"]
        blob = read(plan)
        actual = files(out,label)
        frames = blob["frames"]+blob["branches"]
        order = [f"step-{i:03d}" for i in range(s["count"])]+[f"branch-{i:02d}" for i in range(s["branch_count"])]
        if set(order)!=set(actual):
            if subset:
                raise ValueError(f"{label}: missing {set(order)-set(actual)}")
            continue
        h = []
        native_rows = []
        for key,r in zip(order,frames,strict=True):
            path = actual[key]
            receipt = read(path/"receipt.json")
            verified(path,receipt,r["state_sha256"],s["plan_sha256"])
            with np.load(path/"channel.npz",allow_pickle=False) as f:
                h.append(f["H"][:,0])
                frequency = f["frequency_offsets_hz"]
            native_rows.append(receipt)
        root = actual[order[0]]
        catalog = Planes(read(root/"native-config.json"))
        source = folder/f"{label}.npz"
        anchors = folder/f"{label}-anchor.npz"
        packet = packet_rows([j["physical"] for j in frames])
        np.savez_compressed(source,H=np.stack(h),packet=packet,f=frequency,step_count=s["count"],
                            time=np.asarray([x["physical"]["timestamp"] for x in frames]))
        np.savez_compressed(anchors,H0=h[0],initial_packet=packet[:1],**init_book(root,catalog))
        q = dict(id=label,split=s["split"],kind=s["kind"],source_sha256=digest(source),
                 initial_anchor_sha256=digest(anchors),source=source.name,anchor=anchors.name,
                 states=len(h),steps=s["count"],branches=s["branch_count"],paths=sum(bool(x["paths"]) for x in native_rows),
                 max_CIR_to_CFR_NMSE=max(row["CIR_rebuild"]["nmse"] for row in native_rows if row["paths"]),
                 native_serial_s=sum(row["solve_wall_s"] for row in native_rows),
                 source_cfr_sha256=[x["CSI_sha256"] for x in native_rows])
        write_json(claim,q)
        result.append(q)
        print(label,q["states"],q["paths"],flush=True)
    if subset is None:
        write_json(folder/"manifest.json",dict(episodes=result,domain_sha256=digest(out/"scenario-domain.json"),
                                               seconds=perf_counter()-started))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--episode")
    a=parser.parse_args()
    build(a.out,a.episode)
