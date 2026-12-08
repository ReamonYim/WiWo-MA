"""Compare Full64 physical and learned readout costs on one warmed L40."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn2_device import pose
from dcn_cuda_graph import CapturedField
from dcn4_city import digest, read, write_json
from ssnaes_v2_field import geometry_packets
from ssnaes_v2_numeric import dense
from ssnaes_v3_actor import exhaust
from ssnaes_v3_common import OUT
from ssnaes_v3_field import Evolution
from ssnaes_v3_fit import geometric_features, load_model, propose
from ssnaes_v3_runtime import predict_function


def tail(h):
    return dict(samples=len(h),median_ms=float(np.median(h)),P95_ms=float(np.quantile(h,.95)),
                P99_ms=float(np.quantile(h,.99)))


@torch.inference_mode()
def audit(out):
    target=out/"operator-timing.json"
    if target.exists():
        return
    device=torch.device("cuda:0")
    selected=next(r for r in read(out/"plan.json")["trajectories"] if r["id"]=="episode-41")
    sample=np.ascontiguousarray(geometry_packets(out,selected)[0:1])
    source=torch.as_tensor(sample,device=device)
    inputs={"tx":source}
    scene=Evolution(out,selected["site"],device)
    net=load_model(out,"proposal-32-certified-4",device)
    full=load_model(out,"full-32-raw-4",device)
    bank32=Evolution(out,selected["site"],device,budget=32)

    def propose_field(z):
        x=pose(z)
        los,ref=scene.base(x,scene.prepare(x))
        return los+ref+propose(scene,x,net,32)

    def neural(z):
        x=pose(z)
        coord,length=geometric_features(x)
        g=torch.view_as_complex(full.net(coord).tanh().contiguous())*.0002
        return dense(g,length,*scene.radio).to(torch.complex64)

    choices={"neural-proposal-32":propose_field,"geometry-budget-32":lambda p:bank32(p)[0],
             "full-32-raw-4":neural}
    for name in ("physics-v2","recovery","mixed","coefficient-12-joint-4","coefficient-32-joint-4",
                 "coefficient-80-joint-4","dynamic-32-joint-4"):
        choices[name]=predict_function(out,selected["site"],name,device)[0]
    records={}
    for name,f in choices.items():
        torch.cuda.reset_peak_memory_stats()
        graph=CapturedField(lambda z:f(z["tx"]),inputs)
        for _ in range(9):
            h=graph.run(inputs)
        assert h.shape==(1,40,64,64) and torch.isfinite(h).all()
        t=[]
        for _ in range(80):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            graph.run(inputs)
            b.record()
            b.synchronize()
            t.append(a.elapsed_time(b))
        records[name]=dict(**tail(t),peak_allocated=torch.cuda.max_memory_allocated())
    a=[]
    for k in range(12):
        torch.cuda.synchronize()
        before=perf_counter()
        exhaust(scene.reflector,pose(source))
        torch.cuda.synchronize()
        if k>=2:
            a.append(1000*(perf_counter()-before))
    write_json(target,dict(device=torch.cuda.get_device_name(device),frozen_sha256=digest(out/"fit/frozen.json"),
        resident_graphs=records,offline_first_order_full_mesh=tail(a),
        scope="80 synchronized graph replays per complete Full64 query, excluding mechanical operations. Full-mesh timings include host enumeration and transfer of admitted mode records."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    audit(p.parse_args().out)
