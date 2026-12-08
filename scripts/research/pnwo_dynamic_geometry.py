"""Build physical operands for dynamic Jones evaluation from current legal poses."""

import numpy as np

from pnwo_high_order import prepare


def prepare_actions(
    mesh, cfg, states, discovery, *, rays=2048, radius=5.0, actor_aims=192
):
    # Preserve the canonical SDK endpoints and compute geometry in Float64.
    # Converting an already-computed Float32 distance would preserve its error.
    poses = [
        dict(
            state,
            tx_port_positions=np.asarray(state["tx_port_positions"], dtype=np.float64),
            rx_port_positions=np.asarray(state["rx_port_positions"], dtype=np.float64),
        )
        for state in states
    ]
    return prepare(
        mesh, cfg, poses, rays, radius, actor_aims=actor_aims, discovery=discovery
    )
