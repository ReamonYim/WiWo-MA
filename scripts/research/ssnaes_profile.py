"""Compare warm GPU and transport cost of all Full64 propagation variants."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_bench import timing
from dcn4_city import read, write_json
from ssnaes_runtime import OUT, ResidentEvolution


def measurements(out):
    target=out/"propagation-timing.json"
    if target.exists():
        raise FileExistsError(target)
    s=read(out/"dataset/episode-15.json")
    with np.load(out/"dataset"/s["source"],allow_pickle=False) as a:
        path=a["packet"][:s["steps"]].copy()
    rows=[]
    for method in ("v4","absolute","cir","recurrent","experts","hybrid"):
        for batch in (1,8):
            with ResidentEvolution(out,method=method) as env:
                t=perf_counter()
                env.reset(batch)
                reset=perf_counter()-t
                log=[]
                for number,p in enumerate(path[1:66],1):
                    samp=np.repeat(p[None],batch,axis=0)
                    field=env.query(samp,full=True)
                    if number>12:
                        log.append(env.last)
                rows.append(dict(method=method,batch=batch,setup_s=env.init_s,reset_s=reset,
                                 samples=len(log),report=timing(log),
                                 finite_full_fields=bool(np.isfinite(field).all())))
                print(method,batch,rows[-1]["report"]["GPU_graph_s"]["median"],flush=True)
    write_json(target,dict(results=rows,scope="CUDA Graph warm full CSI, real sequential endpoint packets. No mechanical step in these measurements."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    measurements(p.parse_args().out)
