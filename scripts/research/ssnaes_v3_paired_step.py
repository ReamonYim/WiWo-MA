"""Compare V2 and V3 complete steps on identical controls and resident transport."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_bench import timing
from dcn4_city import digest, write_json
from ssnaes_bench import choose,plant
from ssnaes_domain import STEP
from ssnaes_v2_mechanics import TransactionWorld
from ssnaes_v3_common import OUT,V1
from ssnaes_v3_runtime import ResidentV3


def audit(out):
    path=out/"paired-complete-step.json"
    if path.exists():
        return
    scene,cfg,_,anchor,spec=plant(V1)
    results={}
    sequence=[]
    for name in ("physics-v2","recovery"):
        samples=[]
        world=TransactionWorld(cfg,scene.vehicle)
        world.restore(anchor)
        with ResidentV3(out,method=name) as backend:
            for i in range(200):
                start=perf_counter()
                deadline=(world.tick+1)*STEP
                packet=world.apply(choose(world,spec,0),deadline,packet=True)
                radio=perf_counter()
                observation=backend.query(packet[None])
                end=perf_counter()
                assert observation.shape==(1,1281) and np.isfinite(observation).all()
                if name=="physics-v2":
                    sequence.append(packet.tobytes())
                else:
                    assert packet.tobytes()==sequence[i]
                if i>=20:
                    samples.append(dict(wall_s=end-start,mechanical_packet_s=radio-start,channel_observation_s=end-radio,**backend.last))
        results[name]=dict(warmup=20,reps=len(samples),statistics=timing(samples),initialization_seconds=backend.init_s)
    write_json(path,dict(freeze_sha256=digest(out/"fit/frozen.json"),same_200_physical_packets=True,
        normal_vehicle_speed=True,online_RT=0,methods=results))


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,default=OUT)
    audit(a.parse_args().out)
