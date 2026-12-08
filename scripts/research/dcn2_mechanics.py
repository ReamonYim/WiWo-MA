"""Reuse completed exact actuator preflight and return compact endpoint packets."""

import math

import numpy as np

from pnwo_cir_mechanics import SharedWorld
from wiwo_ma.mechanics import matrix_to_euler
from wiwo_ma.platform.config import array_positions
from wiwo_ma.platform.physics import pose_at
from wiwo_ma.v4.collision import boxes_overlap
from wiwo_ma.v5.actor_mesh import absolute_vertices


class CertifiedWorld(SharedWorld):
    """Keep the platform integrators and exact narrow-phase predicates."""

    def state(self):
        if not getattr(self,"_lightweight",False) or getattr(self,"_inside_tick",False):
            return super().state()
        self._inside_tick=True
        try:
            return super().state()
        finally:
            self._inside_tick=False

    def _check(self,state):
        if not hasattr(self,"_vectors"):
            self._build_certificates()
            self._vectors=tuple(np.array(x) for x in
                                zip(*[(l,h,o,i,lim) for l,h,o,i,_,_,lim in self._envelopes],strict=True))
            self._locked_t=np.array([[k in e[4] for k in range(3)] for e in self._envelopes])
            self._locked_r=np.array([[k in e[5] for k in range(3)] for e in self._envelopes])
        low,high,origin,inverse,limit=self._vectors
        p=np.asarray([c.state.position for c in self.controllers])
        r=np.asarray([c.state.rotation for c in self.controllers]) @ inverse
        angle=np.arccos(np.clip((np.trace(r,axis1=-2,axis2=-1)-1)*.5,-1,1))
        axes=np.stack((r[:,2,1]-r[:,1,2],r[:,0,2]-r[:,2,0],r[:,1,0]-r[:,0,1]),-1)
        scale=np.full(len(r),.5)
        good=(angle>=1e-8)&(angle<math.pi-1e-5)
        scale[good]=angle[good]/(2*np.sin(angle[good]))
        delta=axes*scale[:,None]
        safe=((p>low+1e-11).all() and (p<high-1e-11).all()
              and (angle<math.pi-1e-4).all() and (abs(p-origin)[self._locked_t]<9.9e-9).all()
              and (abs(delta)[self._locked_r]<9.9e-9).all()
              and (np.linalg.norm(delta,axis=1)<limit-1e-10).all())
        if not safe:
            super()._check(state)
            return
        x,r=state["positions"],state["rotations"]
        i,j=self._pairs
        base=self._radii[i]+self._radii[j]
        candidate=np.linalg.norm(x[i]-x[j],axis=-1)<=base+5e-10
        for k,l,radius in zip(i[candidate],j[candidate],base[candidate],strict=True):
            if np.linalg.norm(x[k]-x[l])<=radius+1e-10 and boxes_overlap(
                x[k],r[k],self._half[k],x[l],r[l],self._half[l]
            ):
                raise ValueError("Panel collision")
        for actor in state["actors"]:
            a,orient=np.asarray(actor["position_m"]),np.asarray(actor["rotation_matrix"])
            half=np.asarray(actor["size_m"])*.5
            envelope=self._radii+np.linalg.norm(actor["size_m"])*.5
            close=np.linalg.norm(x-a,axis=-1)<=envelope+5e-10
            for k in np.flatnonzero(close):
                if np.linalg.norm(x[k]-a)<=envelope[k] and boxes_overlap(
                    x[k],r[k],self._half[k],a,orient,half
                ):
                    raise ValueError("Panel/actor collision")

    def _preflight_motion(self):
        super()._preflight_motion()
        if getattr(self, "_record_preflight", False):
            self._cached_tick=self.snapshot()

    def apply(self,actions,end,*,packet=False):
        if actions:
            dt=self.config["timing"]["mechanics_dt_s"]
            period=self.config["timing"]["control_dt_s"]
            target_tick=round(end/dt)
            on_grid=abs(end-target_tick*dt)<=1e-8 and end<=self.config["timing"]["duration_s"]+1e-9
            immediate=math.ceil((self.time-1e-10)/period)*period<=self.time+1e-9
            reuse=on_grid and immediate and not self.scheduled and not self.config["actions"]
            self._lightweight=True
            self._record_preflight=reuse
            self._cached_tick=None
            try:
                self.submit_many(actions)
                if reuse and self._cached_tick is not None and self._cached_tick["tick"]<=target_tick:
                    self.restore(self._cached_tick)
                    self.reuses=getattr(self,"reuses",0)+1
            finally:
                self._cached_tick=None
                self._record_preflight=False
                self._lightweight=False
        if not packet:
            return self.advance_to(end)
        self._lightweight=True
        try:
            physical=self.advance_to(end)
        finally:
            self._lightweight=False
        return self.endpoint_packet(physical)

    def endpoint_packet(self,physical):
        if not hasattr(self,"_arrays"):
            if self.config["radio"]["tx_polarization"]!="V" or self.config["radio"]["rx_polarization"]!="V":
                raise ValueError("Compact transport is specific to the frozen Full64 vertical polarization")
            self._arrays=[array_positions(p["array"]) for _,p in self.panels]
            self._rx_arrays=[array_positions(u["array"]) for u in self.config["users"]]
            self._fixed_rx=all(not u.get("trajectory") for u in self.config["users"])
            self._rx_payload=None
        out=np.zeros(PACKET_WIDTH,np.float64)
        start=0
        for x,r,offset in zip(physical["positions"],physical["rotations"],self._arrays,strict=True):
            n=len(offset)*3
            out[start:start+n]=absolute_vertices(offset,x,r).astype(np.float32).ravel()
            out[192+start:192+start+n]=np.tile(np.deg2rad(matrix_to_euler(r)).astype(np.float32),len(offset))
            start+=n
        assert start==192
        if self._rx_payload is None:
            z=[pose_at(u,self.time) for u in self.config["users"]]
            end=[]
            angles=[]
            for (x,r,_,_),a in zip(z,self._rx_arrays,strict=True):
                end.append(absolute_vertices(a,x,r).astype(np.float32).ravel())
                angles.append(np.tile(np.deg2rad(matrix_to_euler(r)).astype(np.float32),len(a)))
            receiver=np.concatenate([*end,*angles])
            if self._fixed_rx:
                self._rx_payload=receiver
        else:
            receiver=self._rx_payload
        out[384:624]=receiver
        if physical["actors"]:
            a,=physical["actors"]
            out[624:627]=a["position_m"]
            out[627:636]=np.asarray(a["rotation_matrix"]).ravel()
            out[636:639]=np.asarray(a["size_m"])*.5
            out[639]=1.
        else:
            out[627:636]=np.eye(3).ravel()
        return out


PACKET_WIDTH=64*3*2+40*3*2+3+9+3+1


def packet_rows(states):
    data=np.zeros((len(states),PACKET_WIDTH),np.float64)
    for row,state in zip(data,states,strict=True):
        cursor=0
        for key in ("tx_port_positions","tx_port_orientations_rad",
                    "rx_port_positions","rx_port_orientations_rad"):
            x=np.asarray(state[key]).ravel()
            row[cursor:cursor+len(x)]=x
            cursor+=len(x)
        if state["actors"]:
            a,=state["actors"]
            row[cursor:cursor+3]=a["position_m"]
            row[cursor+3:cursor+12]=np.asarray(a["rotation_matrix"]).ravel()
            row[cursor+12:cursor+15]=np.asarray(a["size_m"])*.5
            row[-1]=1.
        else:
            row[cursor+3:cursor+12]=np.eye(3).ravel()
    return data
