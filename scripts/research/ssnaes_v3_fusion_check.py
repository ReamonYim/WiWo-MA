"""Quantify the exact cost and numerical impact of sparse static synthesis."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from dcn2_device import pose
from dcn_cuda_graph import CapturedField
from dcn_fit import rate
from dcn4_city import read, write_json
from ssnaes_v2_field import geometry_packets
from ssnaes_v2_numeric import timed
from ssnaes_v3_common import OUT
from ssnaes_v3_field import Evolution


@torch.inference_mode()
def run(out):
    path=out/"static-fusion.json"
    if path.exists():
        return
    d=torch.device("cuda:0")
    records=[]
    for r in read(out/"plan.json")["trajectories"]:
        if r["split"] not in ("train","validation"):
            continue
        exact=Evolution(out,r["site"],d)
        fast=Evolution(out,r["site"],d,static_fused=True)
        packet=geometry_packets(out,r)
        for i in (0,4,7,10,14):
            x=torch.as_tensor(packet[i:i+1],device=d)
            a=exact(x)[0]
            b=fast(x)[0]
            norm=(a-b).abs().square().sum()/a.abs().square().sum()
            e=rate(a,a).sum()
            f=rate(a,b).sum()
            records.append(dict(id=r["id"],index=i,max_abs=float(abs(a-b).max()),relative_NMSE=float(norm),
                deployed_MRT_delta=float(f-e)))
    for version,engine in (("old",exact),("fused",fast)):
        cached=engine.prepare(pose(x),cache_wave=True)
        for label,func in (("moving",lambda p:engine(p["tx"])[0]),
                           ("cached",lambda p:sum(engine.base(pose(p["tx"]),cached)))):
            op=CapturedField(func,{"tx":x})
            result=timed(lambda:op.run({"tx":x}),80)
            records.append(dict(version=version,scenario=label,numbers=result))
    e=[q["max_abs"] for q in records if "max_abs" in q]
    write_json(path,dict(device=torch.cuda.get_device_name(d),threshold=2.e-9,max_abs=max(e),
        same_threshold_pass=max(e)<=2.e-9,detail=records,
        scope="Six training and validation windows, all physical Full64 output. Cached profile times the static stage. Phase and sum remain FP64 before the single complex64 write."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
