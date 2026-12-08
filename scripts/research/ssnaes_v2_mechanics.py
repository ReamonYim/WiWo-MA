"""Keep the existing integration and collision predicates while reducing transaction copies."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_bench import timing
from dcn4_city import read, write_json
from dcn4_mechanics import MobilityWorld
from ssnaes_bench import choose, plant
from ssnaes_v2_data import OLD, OUT, STEP
from wiwo_ma.platform.physics import pose_at
from wiwo_ma.platform.storage import encode


class TransactionWorld(MobilityWorld):
    """Only the private advance transaction uses shallow command histories."""

    def apply(self, actions, end, *, packet=False):
        self._transaction = True
        try:
            return super().apply(actions,end,packet=packet)
        finally:
            self._transaction = False

    def snapshot(self):
        if not getattr(self,"_transaction",False):
            return super().snapshot()
        return dict(configuration=self.configuration,tick=self.tick,action_index=self.action_index,
                    controllers=[c.snapshot() for c in self.controllers],
                    auto_stops=self.auto_stops.copy(),executed=self.executed.copy(),scheduled=self.scheduled.copy())

    def restore(self, snapshot):
        if not getattr(self,"_transaction",False):
            return super().restore(snapshot)
        if snapshot["configuration"]!=self.configuration or len(snapshot["controllers"])!=len(self.controllers):
            raise ValueError("Snapshot configuration does not match")
        self.tick=snapshot["tick"]
        self.action_index=snapshot["action_index"]
        self.auto_stops=snapshot["auto_stops"].copy()
        self.executed=snapshot["executed"].copy()
        self.scheduled=snapshot["scheduled"].copy()
        for control, state in zip(self.controllers,snapshot["controllers"],strict=True):
            control.restore(state)

    def state(self):
        if not getattr(self,"_inside_tick",False) or not hasattr(self,"_identity_base"):
            if getattr(self,"_inside_tick",False):
                bs=self.config["base_stations"]
                b=pose_at(bs[0],0.)
                self._identity_base=(len(bs)==1 and not bs[0].get("trajectory")
                    and bs[0].get("motion",{}).get("model","fixed")=="fixed"
                    and np.array_equal(b[1],np.eye(3)) and not np.any(b[2]) and not np.any(b[3]))
                self._base_position=b[0]
            return super().state()
        if not self._identity_base:
            return super().state()
        # Build and share precisely the parent's exogenous Actor pose at
        # each physical tick. Never borrow actuator data from another world.
        if self.tick not in self.exogenous:
            super().state()
        states=[x.state for x in self.controllers]
        _,actor=self.exogenous[self.tick]
        return dict(positions=self._base_position+np.array([x.position for x in states]),
                    rotations=np.array([x.rotation for x in states]),velocities=np.array([x.velocity for x in states]),
                    actors=actor)

    def _preflight_motion(self):
        ends=[self.time]
        for c in self.controllers:
            # A controller with no pending delivery has exactly the same
            # settlement bound before and after the original deepcopy.
            trial=c
            if c.pending:
                trial=deepcopy(c)
                arrival=max(x[0] for x in trial.pending)
                trial.advance(max(0.,arrival-trial.state.time))
            if trial.velocity_command is None:
                ends.append(trial.settle_end)
        for j,(tick,_) in self.auto_stops.items():
            m=self.panels[j][1]["mechanics"]
            ends.append(tick*self.config["timing"]["mechanics_dt_s"]+2*max(
                m["max_speed_m_s"]/m["max_acceleration_m_s2"],
                m["max_angular_speed_rad_s"]/m["max_angular_acceleration_rad_s2"]))
        dt=self.config["timing"]["mechanics_dt_s"]
        bound=self.config["timing"]["duration_s"]
        horizon=min(max(ends),bound)
        self.advance_to(min(bound,math.ceil((horizon-1e-10)/dt)*dt),script=False)
        if getattr(self,"_record_preflight",False):
            self._cached_tick=self.snapshot()


def verify(out, steps):
    path=out/"mechanical-v2.json"
    if path.exists():
        return
    scene,cfg,ref,snapshot,spec=plant(OLD)
    fast=TransactionWorld(cfg,scene.vehicle)
    fast.restore(snapshot)
    rows={k:[] for k in ("reference","V2")}
    agree=0
    for j in range(steps):
        t=(ref.tick+1)*STEP
        cmd=choose(ref,spec,0)
        a=perf_counter()
        old=ref.apply(cmd,t,packet=True)
        rows["reference"].append(dict(seconds=perf_counter()-a,command=bool(cmd)))
        a=perf_counter()
        new=fast.apply(cmd,t,packet=True)
        rows["V2"].append(dict(seconds=perf_counter()-a,command=bool(cmd)))
        np.testing.assert_array_equal(old,new)
        assert encode(ref.snapshot())==encode(fast.snapshot()), j
        agree+=1
    illegal=deepcopy(next(entry for entry in read(OLD/"plans/episode-15.json")["frames"] if entry["command"])["command"])
    illegal[0]["position_m"][0]+=9.
    for w in (ref,fast):
        initial=encode(w.snapshot())
        try:
            w.apply(illegal,(w.tick+1)*STEP,packet=True)
        except ValueError:
            assert initial==encode(w.snapshot())
        else:
            raise AssertionError("Invalid workspace transaction accepted")
    write_json(path,dict(steps=agree,controller_snapshot_exact=True,packet_max_abs=0.,invalid_rollback_exact=True,
                         results={k:{name:timing([{"wall_s":r["seconds"]} for r in records if mode is None or r["command"]==mode])
                                     for name,mode in (("all",None),("command",True),("quiet",False))} for k,records in rows.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--steps",type=int,default=160)
    a=p.parse_args()
    verify(a.out,a.steps)
