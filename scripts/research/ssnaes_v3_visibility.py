"""Audit measured LOS occlusion and recovery on a fixed resolved link set."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from dcn4_city import digest, read, write_json
from ssnaes_v2_field import geometry_packets, load_definition
from ssnaes_v3_common import OUT, V2
from ssnaes_v3_evaluate import actor_metrics
from ssnaes_v3_field import Evolution


@torch.inference_mode()
def audit(out):
    target=out/"static-visibility-evaluation.json"
    if target.exists():
        return
    freeze=out/"fit/frozen.json"
    data={}
    device=torch.device("cuda:0")
    for r in read(out/"plan.json")["trajectories"]:
        if r["split"]!="test" or r["kind"]!="event":
            continue
        f=out/"certified"/f"{r['id']}.npz"
        assert digest(f)==read(f.with_suffix(".json"))["array_sha256"]
        with np.load(f,allow_pickle=False) as x:
            los=torch.as_tensor(x["certified"][:,0],device=device)
            mask=torch.as_tensor(x["certified_coverage"][:,0],device=device).any(0).expand(len(los),-1,-1)
        q=torch.as_tensor(geometry_packets(out,r),device=device)
        models={}
        v2=load_definition(V2,r["site"],device)
        v3=Evolution(out,r["site"],device)
        for label,readout in (("V2-frozen-static",lambda p:v2.geometry(p)[0]),
                              ("V3-restored-LOS",lambda p:v3(p)[2])):
            forecast=torch.cat([readout(x) for x in q.split(1)])
            models[label]=actor_metrics(forecast,los,mask)
        data[r["id"]]=dict(resolved_link_count=int(mask[0].sum()),methods=models)
    write_json(target,dict(frozen_sha256=digest(freeze),reference="Independently validated partial LOS on the common-window link set.",
          events=data))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    audit(p.parse_args().out)
