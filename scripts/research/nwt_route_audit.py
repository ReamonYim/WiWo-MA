"""Geometric preflight of archived one-car trajectories for corpus splits."""
import argparse
import json
from pathlib import Path

import numpy as np

from nwt_transport_study import SceneSupport
from wiwo_ma.mechanics import euler_to_matrix
from wiwo_ma.neural_sim_v2.town import Track, Vehicle
from wiwo_ma.neural_sim_v3.native import digest
from wiwo_ma.platform.config import ROOT, load


def audit(assets):
    vehicle=Vehicle(assets/"vehicle-receipt.json")
    geometry=SceneSupport(load(assets/"dynamic-config.json"))
    records=[]
    for path in sorted((ROOT/"assets/town02/car_coordinate/OneCar").glob("*/car1.csv")):
        receipt=dict(path=str(path.relative_to(ROOT)),sha256=digest(path))
        try:
            track=Track(path,vehicle.size[2]/2)
        except ValueError as error:
            records.append(dict(receipt,rejected=str(error)))
            continue
        times=np.unique(np.round(np.linspace(.45,track.timestamps[-1]-.45,96),2))
        centers=track.position(times)
        speed=track.position(times,1)
        lateral=np.column_stack((-speed[:,1],speed[:,0],np.zeros(len(times))))
        lateral/=np.linalg.norm(lateral,axis=1)[:,None]
        tx=centers+4*lateral+[0,0,1]
        rx=centers-4*lateral+[0,0,1]
        ground=geometry.static.blocked(centers-[0,0,.6],centers+[0,0,.35])
        overhead=geometry.static.blocked(centers+[0,0,.35],centers+[0,0,1.8])
        clear=~geometry.static.blocked(tx,rx)
        links=[]
        for i,t in enumerate(times):
            if not (ground[i] and not overhead[i] and clear[i]):
                continue
            line=[]
            for t1 in (t-.45,t,t+.45):
                p,r,_,_=track.pose(t1)
                line.append(bool(vehicle.blocked(tx[i:i+1],rx[i:i+1],
                   dict(position_m=p,rotation_matrix=euler_to_matrix(r)))[0]))
            if line==[False,True,False]:
                links.append(dict(tick=int(round(t*100)),tx_m=tx[i].tolist(),rx_m=rx[i].tolist()))
        records.append(dict(receipt,id=path.parent.name.split(" (")[0],duration_s=track.timestamps[-1],
                            ground_hits=int(ground.sum()),overhead_hits=int(overhead.sum()),
                            position_samples=len(times),geometric_clear_blocked_clear_candidates=links))
    return dict(scope="Geometry only. A witness at a road point does not validate vehicle EM parameters.",
                source_asset_hash=digest(assets/"vehicle-receipt.json"),records=records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,default=ROOT/"artifacts/neural_sim_v3/town-assets")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=audit(a.assets)
    with a.out.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
