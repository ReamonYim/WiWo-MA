"""Compare the resident mixed paths against the independent CPU stationary solve."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from dcn2_device import pose
from dcn4_city import read, write_json
from ssnaes_v2_field import geometry_packets
from ssnaes_v3_actor import reflector
from ssnaes_v3_common import OUT
from ssnaes_v3_mixed import Mixed, trace


@torch.inference_mode()
def run(out):
    stamp=out/"mixed-geometry-parity.json"
    if stamp.exists():
        return
    device=torch.device("cuda:0")
    r=reflector(out,device)
    engine=Mixed(out,device,r)
    report=[]
    with np.load(out/"mixed-bank.npz",allow_pickle=False) as z:
        chains={k:z[f"{k}_surface"] for k in engine.rows}
    for row in read(out/"plan.json")["trajectories"]:
        if row["split"] not in ("train","validation"):
            continue
        p=geometry_packets(out,row)
        for i in (0,7,14):
            x=pose(torch.as_tensor(p[i:i+1],device=device))
            with np.load(out/"higher"/row["id"]/f"{i:03d}.npz",allow_pickle=False) as data:
                for order,(link,*params) in engine.rows.items():
                    k=f"{order}_link"
                    if k not in data.files:
                        continue
                    ref={(l,*s):(g,t) for l,s,g,t in zip(data[k],data[f"{order}_surface_ids"],
                        data[f"{order}_gain"],data[f"{order}_length"],strict=True)}
                    gain,length,visible=trace(x,link,*params,r,order)
                    selected=[(a,r) for a,r in ((i,ref.get((l,*s))) for i,(l,s) in enumerate(
                                   zip(link.tolist(),chains[order],strict=True))) if r is not None]
                    if not selected:
                        continue
                    j,values=zip(*selected,strict=True)
                    c,d=zip(*values,strict=True)
                    gp=gain[0,list(j)].cpu().numpy()
                    lp=length[0,list(j)].cpu().numpy()
                    n=visible[0,list(j)].cpu().numpy()
                    c,d=np.asarray(c),np.asarray(d)
                    report.append(dict(id=row["id"],frame=i,order=order,exact_identity_matches=len(j),
                        passes_GPU=int(n.sum()),max_abs_demod_gain=float(abs(gp[n]-c[n]).max(initial=0)),
                        max_abs_length_m=float(abs(lp[n]-d[n]).max(initial=0))))
    write_json(stamp,dict(device=torch.cuda.get_device_name(device),records=report,
        scope="Independent geometry-only CPU discovery/composition versus GPU finite re-solve. Restricts matching to identical ordered non-quantized primitive chains."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
