"""Reuse static discovery and propose new Actor-interaction chains at its current pose."""

from time import perf_counter

import numpy as np

from pnwo_high_order import Scene


def compose_actor(static, dynamic, scene, receiver):
    """Build bounded, geometry-only cross-order proposals on registered surfaces."""
    actor = {
        i
        for chain in dynamic
        for i in chain
        if scene.planes[i][2] >= scene.mesh.static_count
    }

    def distance(i):
        return np.linalg.norm(scene.planes[i][0] - receiver)

    proposals = set()
    for surface in sorted(actor, key=lambda i: (distance(i), i))[:2]:
        for order, budget in ((1, 3), (2, 2)):
            pool = sorted(
                (c for c in static if len(c) == order),
                key=lambda c: (distance(c[-1]), c),
            )[:budget]
            for chain in pool:
                for i in range(order + 1):
                    proposals.add(chain[:i] + (surface,) + chain[i:])
    return proposals


class LocalModes:
    """Maintain a bounded static cache keyed by actual BS/RX geometry."""

    def __init__(self, mesh, *, actor_probes=True, compose=True):
        self.mesh = mesh
        self.actor_probes = actor_probes
        self.compose = compose
        self.static_key = self.dynamic_key = None
        self.last = {}

    def __call__(self, first, base, rx, rays, radius, actor_aims, nested):
        key = (base.tobytes(), rx.tobytes(), rays, radius, nested)
        actor = first["actors"][0] if first["actors"] else None
        pose = (
            tuple(
                np.asarray(actor[k], float).tobytes()
                for k in ("position_m", "rotation_matrix")
            )
            if actor
            else ()
        )
        if (key, pose, actor_aims) == self.dynamic_key:
            self.last = dict(
                static_cache_hit=True, local_cache_hit=True, static_s=0.0, actor_s=0.0
            )
            return *self.active, True
        t = perf_counter()
        static_hit = key == self.static_key
        if not static_hit:
            steady = Scene(self.mesh, None)
            routes = steady.discover(base, rx, rays, radius, nested=nested)
            self.triangles = np.array([row[2] for row in steady.planes], dtype=int)
            self.static_routes = routes
            self.static_key = key
        static_s = 0.0 if static_hit else perf_counter() - t
        t = perf_counter()
        scene = Scene(self.mesh, actor)
        code = scene.register(self.triangles) if len(self.triangles) else []
        static = [
            {tuple(code[list(chain)]) for chain in group}
            for group in self.static_routes
        ]
        local = [set() for _ in rx]
        if self.actor_probes:
            scene.discover_actor(base, rx, radius, actor_aims, local)
        new = [
            compose_actor(st, lo, scene, x) if self.compose else set()
            for st, lo, x in zip(static, local, rx, strict=True)
        ]
        routes = [st | lo | c for st, lo, c in zip(static, local, new, strict=True)]
        self.dynamic_key = (key, pose, actor_aims)
        self.active = scene, routes
        self.last = dict(
            static_cache_hit=static_hit,
            local_cache_hit=False,
            static_s=static_s,
            actor_s=perf_counter() - t,
            new_actor_routes=sum(map(len, local)),
            composed_routes=sum(
                len(c - st - lo) for st, lo, c in zip(static, local, new, strict=True)
            ),
        )
        return scene, routes, False
