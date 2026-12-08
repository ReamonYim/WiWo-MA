"""Use collision-only state inside the original TownWorld tick, and measure it."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json, event
from nwt_corpus import Scenes
from nwt_production import BASE, read_schedule
from wiwo_ma.mechanics import euler_to_matrix
from wiwo_ma.neural_sim_v2.town import ACTOR, TownWorld
from wiwo_ma.neural_sim_v2.train import percentiles
from wiwo_ma.platform.physics import constrained_target, pose_at
from wiwo_ma.platform.storage import encode, plain


class BranchWorld(TownWorld):
    """The platform tick reads only geometry for its safety certificate."""

    def _advance_tick(self):
        self._inside_tick = True
        try:
            super()._advance_tick()
        finally:
            self._inside_tick = False

    def state(self):
        if not getattr(self,"_inside_tick",False):
            return super().state()
        bs = [pose_at(b,self.time) for b in self.config["base_stations"]]
        positions, rotations, velocities = [], [], []
        for (i,_),controller in zip(self.panels,self.controllers,strict=True):
            p,r,v,w = bs[i]
            s = controller.state
            offset = r@s.position
            positions.append(p+offset)
            rotations.append(r@s.rotation)
            velocities.append(v+r@s.velocity+np.cross(w,offset))
        actors = []
        for a in self.config["actors"]:
            if a["id"]==ACTOR:
                point,yaw,_,_ = self.vehicle.track.pose(self.time)
                rotation = euler_to_matrix(yaw)
            else:
                point,rotation,_,_ = pose_at(a,self.time)
            actors.append(dict(position_m=point,rotation_matrix=rotation,size_m=a["size_m"]))
        return dict(positions=np.asarray(positions),rotations=np.asarray(rotations),
                    velocities=np.asarray(velocities),actors=actors)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--counts",type=int,nargs="+",default=[8])
    args=p.parse_args()
    if min(args.counts)<1 or args.out.exists():
        p.error("Use positive branch counts and a new output file")
    item=next(row["item"] for row in read_schedule()["tasks"] if row["scale"]=="full64"
              and row["item"]["split"]=="validation")
    support=Scenes(BASE/"town-assets","full64")
    cfg,_=support.group(item)
    t_start=max(0.,(item["tick"]-40)//10/10)
    t_end=item["tick"]/100
    a=TownWorld(cfg,support.vehicle)
    b=BranchWorld(cfg,support.vehicle)
    begin=perf_counter()
    a.advance_to(t_start)
    history_a=perf_counter()-begin
    begin=perf_counter()
    b.advance_to(t_start)
    history_b=perf_counter()-begin
    snap=[w.snapshot() for w in (a,b)]
    if encode(snap[0]) != encode(snap[1]):
        raise ValueError("Shared prefix changed")
    states=[]
    sizes={}
    bs=cfg["base_stations"][0]
    for n in args.counts:
        seconds=[[],[]]
        begin=perf_counter()
        for i in range(n):
            r=(i+1)/(n+1)
            # Alternate single/dual panel inputs to verify the joint path.
            action=[constrained_target(cfg,bs["id"],bs["panels"][0]["id"],[r*.001,0,0],[0,0,-r*.0005])]
            if i%2:
                action.append(constrained_target(cfg,bs["id"],bs["panels"][1]["id"],[-r*.001,0,0],[0,0,r*.0005]))
            observed=[]
            for k,world in enumerate((a,b)):
                t=perf_counter()
                world.restore(snap[k])
                world.submit_many(action)
                observed.append(world.advance_to(t_end))
                seconds[k].append(perf_counter()-t)
            if plain(observed[0]) != plain(observed[1]):
                raise ValueError("Modified mechanical state, endpoint, or timing")
            states.append(np.asarray(observed[1]["tx_port_positions"]).tobytes())
            if (i+1)%8==0 or i+1==n:
                event("mechanics_benchmark",size=n,done=i+1,wall_s=perf_counter()-begin)
        sizes[str(n)]=dict(legacy_s=percentiles(seconds[0]),optimized_s=percentiles(seconds[1]),
                           legacy_action_per_s=n/sum(seconds[0]),optimized_action_per_s=n/sum(seconds[1]))
    for k,world in enumerate((a,b)):
        world.restore(snap[k])
        illegal=dict(action[0],position_m=[1e4,1e4,1e4])
        try:
            world.submit_many([illegal])
        except ValueError:
            assert encode(world.snapshot())==encode(snap[k])
        else:
            raise AssertionError("Mechanical preflight admitted illegal workspace action")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.out,dict(shared_history_legacy_s=history_a,shared_history_optimized_s=history_b,
                 exact_state_and_control_snapshot=True,out_of_workspace_rejected_and_rolled_back=True,
                 distinct_actual_TX_positions=len(set(states)),batches=sizes))


if __name__=="__main__":
    main()
