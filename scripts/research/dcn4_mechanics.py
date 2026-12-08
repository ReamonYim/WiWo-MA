"""Keep exact V3 motion and refresh only moving user endpoint slots."""

import numpy as np

from dcn3_clock import ContinuousWorld
from wiwo_ma.mechanics import matrix_to_euler
from wiwo_ma.platform.physics import pose_at
from wiwo_ma.v5.actor_mesh import absolute_vertices


class MobilityWorld(ContinuousWorld):
    def endpoint_packet(self, physical):
        result = super().endpoint_packet(physical)
        if not hasattr(self, "_moving_receivers"):
            self._moving_receivers = [i for i, u in enumerate(self.config["users"])
                                      if u.get("trajectory") or u.get("motion", {}).get("model")=="bounded_quintic"]
            if self._moving_receivers:
                self._rx_payload = result[384:624].copy()
        for i in self._moving_receivers:
            p, r, _, _ = pose_at(self.config["users"][i], self.time)
            result[384+3*i:387+3*i] = absolute_vertices(self._rx_arrays[i], p, r).astype(np.float32).ravel()
            result[504+3*i:507+3*i] = np.deg2rad(matrix_to_euler(r)).astype(np.float32)
        return result
