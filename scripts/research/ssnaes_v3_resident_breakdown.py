"""Separate resident transfer, propagation, observation and reward timings."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from dcn_cuda_graph import CapturedField
from dcn_fit import rate
from dcn4_city import digest,read,write_json
from ssnaes_v2_field import geometry_packets
from ssnaes_v3_common import OUT
from ssnaes_v3_runtime import predict_function


@torch.inference_mode()
def audit(out):
    result=out/"resident-breakdown.json"
    if result.exists():
        return
    device=torch.device("cuda:0")
    row=next(r for r in read(out/"plan.json")["trajectories"] if r["id"]=="episode-41")
    frame=geometry_packets(out,row)
    field,_=predict_function(out,row["site"],None,device)
    runs={}
    for n in (1,8,32):
        host=torch.as_tensor(np.tile(frame,(3,1))[:n])
        source=host.to(device)
        query={}
        for q in source.split(8):
            if len(q) not in query:
                query[len(q)]=CapturedField(lambda a:field(a["tx"]),{"tx":q})
        data=[]
        for iteration in range(70):
            events=[torch.cuda.Event(enable_timing=True) for _ in range(6)]
            events[0].record()
            packet=host.to(device)
            events[1].record()
            h=torch.cat([query[len(p)].run({"tx":p}) for p in packet.split(8)])
            events[2].record()
            o=h[:,:,:4,::8].reshape(n,-1)
            events[3].record()
            r=rate(h,h).sum(-1).to(torch.complex64)
            events[4].record()
            a=torch.cat((r[:,None],o),dim=-1).cpu()
            events[5].record()
            events[5].synchronize()
            assert a.shape==(n,1+40*4*8) and torch.isfinite(a).all()
            if iteration>=10:
                data.append([x.elapsed_time(y) for x,y in zip(events[:-1],events[1:],strict=True)])
        times=np.asarray(data)
        runs[str(n)]={k:dict(median_ms=float(np.median(v)),P95_ms=float(np.quantile(v,.95)),
            P99_ms=float(np.quantile(v,.99)),samples=len(v)) for k,v in zip(
            ("H2D","propagation","observation","reward","D2H"),times.T,strict=True)}
    write_json(result,dict(device=torch.cuda.get_device_name(device),frozen_sha256=digest(out/"fit/frozen.json"),
         rows=runs,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
         scope="Resident runtime constituent stages, excluding the mechanical stage. Uses the same physical packet, CSI, observation and reward generation."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    audit(p.parse_args().out)
