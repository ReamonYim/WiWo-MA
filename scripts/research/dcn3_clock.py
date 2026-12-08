"""Exact stationary-actuator tick transaction with live Actor collision checks."""

import numpy as np

from dcn2_mechanics import PACKET_WIDTH, CertifiedWorld
from wiwo_ma.mechanics import matrix_to_euler
from wiwo_ma.platform.physics import pose_at
from wiwo_ma.v5.actor_mesh import absolute_vertices


class ContinuousWorld(CertifiedWorld):
    """Pre-check the one-tick quiet result before writing actuator clocks.

    Moving actuators and scheduled commands use the original integration path.
    """

    def apply(self,actions,end,*,packet=False):
        dt=self.config["timing"]["mechanics_dt_s"]
        next_tick=self.tick+1
        clock=next_tick*dt
        current=self.time
        if (actions or self.scheduled or self.config["actions"] or self.auto_stops
                or abs(end-clock)>1e-8 or end>self.config["timing"]["duration_s"]+1e-9
                or any(b.get("trajectory") for b in self.config["base_stations"])
                or not all(c.state.completed and not c.pending and c.velocity_command is None
                           and c.translation is None and abs(c.state.time-current)<=1e-8
                           and np.count_nonzero(c.state.velocity)==0
                           and np.count_nonzero(c.state.angular_velocity)==0
                           for c in self.controllers)):
            return super().apply(actions,end,packet=packet)
        # With a mechanically quiet base/truss, only exogenous pose can
        # change the collision state. Command/velocity fallbacks preserve the
        # original inter-tick swept clearance computation.
        old=self.tick
        self.tick=next_tick
        self._inside_tick=True
        try:
            light=super().state()
            self._check(light)
        except BaseException:
            self.tick=old
            raise
        finally:
            self._inside_tick=False
        for c in self.controllers:
            c.advance(dt,timestamp_end=clock)
        self.quiet_ticks=getattr(self,"quiet_ticks",0)+1
        return self.endpoint_packet(light) if packet else self.state()

    def endpoint_packet(self, physical):
        """Refresh changed panel endpoints and pack the current UE and Actor states."""
        positions = np.asarray(physical["positions"])
        rotations = np.asarray(physical["rotations"])
        if not hasattr(self, "_packed_tx"):
            packet = super().endpoint_packet(physical)
            self._packed_tx = packet[:384].copy()
            self._previous_positions = positions.copy()
            self._previous_rotations = rotations.copy()
            return packet

        changed = (positions != self._previous_positions).any(-1)
        changed |= (rotations != self._previous_rotations).any((-1, -2))
        for panel in np.flatnonzero(changed):
            offset = self._arrays[panel]
            p, r = positions[panel], rotations[panel]
            start = panel * 12
            self._packed_tx[start:start + 12] = absolute_vertices(offset, p, r).astype(np.float32).ravel()
            self._packed_tx[192 + start:204 + start] = np.tile(np.deg2rad(matrix_to_euler(r)).astype(np.float32), 4)
        self._previous_positions[changed] = positions[changed]
        self._previous_rotations[changed] = rotations[changed]

        out = np.zeros(PACKET_WIDTH, np.float64)
        out[:384] = self._packed_tx
        if self._rx_payload is None:
            receiver = [pose_at(u, self.time) for u in self.config["users"]]
            ports = [absolute_vertices(a, x, r).astype(np.float32).ravel()
                     for (x, r, _, _), a in zip(receiver, self._rx_arrays, strict=True)]
            angles = [np.tile(np.deg2rad(matrix_to_euler(r)).astype(np.float32), len(a))
                      for (_, r, _, _), a in zip(receiver, self._rx_arrays, strict=True)]
            out[384:624] = np.concatenate([*ports, *angles])
        else:
            out[384:624] = self._rx_payload
        if physical["actors"]:
            actor, = physical["actors"]
            out[624:627] = actor["position_m"]
            out[627:636] = np.asarray(actor["rotation_matrix"]).ravel()
            out[636:639] = np.asarray(actor["size_m"]) * .5
            out[639] = 1.
        else:
            out[627:636] = np.eye(3).ravel()
        return out
