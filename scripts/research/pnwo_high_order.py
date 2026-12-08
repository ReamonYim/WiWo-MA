"""Discover finite-plane interaction modes on the whole mesh and solve their exact fields."""

import ctypes as ct
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from pnwo_v2_geometry import Atlas, angular_operands, dot, stationary
from wiwo_ma.neural_sim.wave import rotations, unit
from wiwo_ma.neural_sim_v2.visibility import CompiledVisibility
from wiwo_ma.platform.config import ROOT, frequency_offsets


class FirstHit:
    def __init__(self, library):
        lib = ct.CDLL(str(Path(library).resolve()))
        self.binding = lib.nwif_first_hit
        self.binding.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
        ]
        self.binding.restype = ct.c_int

    def __call__(self, bvh, first, last):
        if not isinstance(bvh, CompiledVisibility):
            raise TypeError("The spatial tree must have the compiled node layout")
        a, b = (np.ascontiguousarray(x, dtype=float) for x in (first, last))
        if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
            raise ValueError("Expected matching (N,3) segment endpoints")
        ids = np.empty(len(a), np.int32)
        fraction = np.empty(len(a))
        if self.binding(
            bvh.nodes.ctypes.data,
            len(bvh.nodes),
            bvh.indices.ctypes.data,
            bvh.triangles.ctypes.data,
            a.ctypes.data,
            b.ctypes.data,
            len(a),
            ids.ctypes.data,
            fraction.ctypes.data,
        ):
            raise RuntimeError("BVH traversal exceeded its stack capacity")
        return ids, fraction


def compile_first_hit(output):
    source = ROOT / "src/wiwo_ma/neural_sim_v3/first_hit.c"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O3",
            "-fPIC",
            "-shared",
            str(source),
            "-lm",
            "-o",
            str(output),
        ],
        check=True,
    )


def fibonacci(count):
    i = np.arange(count, dtype=float)
    z = 1 - 2 * (i + 0.5) / count
    theta = np.pi * (3 - np.sqrt(5)) * i
    r = np.sqrt(1 - z * z)
    return np.stack((r * np.cos(theta), r * np.sin(theta), z), axis=1)


def unfold(tx, rx, origin, normal):
    """Image solve on supporting planes before locating the finite union members."""
    images = [tx]
    for p, n in zip(origin.swapaxes(0, 1), normal.swapaxes(0, 1), strict=True):
        last = images[-1]
        images.append(last - 2 * dot(last - p, n)[:, None] * n)
    points = [rx]
    valid = np.ones(len(tx), bool)
    for i in reversed(range(origin.shape[1])):
        target = points[-1]
        ray = images[i + 1] - target
        value = dot(ray, normal[:, i])
        f = np.divide(
            dot(origin[:, i] - target, normal[:, i]),
            value,
            out=np.zeros_like(value),
            where=abs(value) > 1e-11,
        )
        valid &= (f > 1e-9) & (f < 1 - 1e-9)
        points.append(target + f[:, None] * ray)
    chain = np.stack([tx, *reversed(points)], axis=1)
    valid &= (
        dot(chain[:, :-2] - origin, normal) * dot(chain[:, 2:] - origin, normal) > 0
    ).all(1)
    return chain, valid


class Mesh(Atlas):
    """Same Town02 meshes, exact position-only discovery and a finite union locator."""

    def fit_static(self):
        pass  # Use all mesh triangles through the existing BVH.

    def __init__(self, cfg, hit, scale):
        super().__init__(cfg, [], 0, scale)
        self.nearest = hit
        static_count = len(self.static.triangles)
        self.static_count = static_count
        if not np.array_equal(self.actor_tri, self.actor.triangles):
            raise ValueError(
                "Actor material mapping and spatial index use different triangle order"
            )
        self.materials = np.concatenate(
            (self.support.geom.surface_material, self.actor_mat)
        )
        self.material_keys, self.material_indices = np.unique(
            self.materials, axis=0, return_inverse=True
        )
        self.prepared_environment = None

    def scene(self, physical):
        if len(physical["actors"]) > 1:
            raise ValueError("This experiment binds one articulated scene vehicle")
        actor = physical["actors"][0] if physical["actors"] else None
        return Scene(self, actor)

    def discover(self, first, base, rx, rays, radius, actor_aims, nested):
        actor = first["actors"][0] if first["actors"] else None
        pose = (
            tuple(
                np.asarray(actor[key], dtype=float).tobytes()
                for key in ("position_m", "rotation_matrix")
            )
            if actor
            else ()
        )
        key = (base.tobytes(), rx.tobytes(), pose, rays, radius, actor_aims, nested)
        if self.prepared_environment and self.prepared_environment[0] == key:
            _, scene, routes = self.prepared_environment
            return scene, routes, True
        scene = self.scene(first)
        routes = scene.discover(base, rx, rays, radius, actor_aims, nested)
        self.prepared_environment = (key, scene, routes)
        return scene, routes, False


class Scene:
    def __init__(self, mesh, actor):
        self.mesh = mesh
        self.actor = actor
        self.surface_ids = {}
        self.planes = []
        if actor:
            self.rotation = np.asarray(actor["rotation_matrix"], dtype=float)
            self.translation = np.asarray(actor["position_m"], dtype=float)
            self.actor_triangles = mesh.actor_tri @ self.rotation.T + self.translation

    def triangles(self, ids):
        actor = ids >= self.mesh.static_count
        triangles = np.empty((*ids.shape, 3, 3))
        triangles[~actor] = self.mesh.static.triangles[ids[~actor]]
        if actor.any():
            triangles[actor] = self.actor_triangles[ids[actor] - self.mesh.static_count]
        return triangles

    def first_hit(self, start, end):
        hit, fraction = self.mesh.nearest(self.mesh.static, start, end)
        if self.actor:
            to_local = lambda x: (x - self.translation) @ self.rotation
            car, t = self.mesh.nearest(self.mesh.actor, to_local(start), to_local(end))
            nearer = (car >= 0) & (t < fraction)
            hit[nearer] = car[nearer] + self.mesh.static_count
            fraction[nearer] = t[nearer]
        return hit, fraction

    def geometry(self, ids):
        tri = self.triangles(ids)
        p = tri[..., 0, :]
        n = unit(np.cross(tri[..., 1, :] - p, tri[..., 2, :] - p))
        pivot = np.take_along_axis(n, np.argmax(abs(n), axis=-1)[..., None], axis=-1)
        return p, n * np.sign(pivot)

    def register(self, ids):
        unique, inverse = np.unique(ids, return_inverse=True)
        p, n = self.geometry(unique)
        values = np.column_stack(
            (
                np.rint(n * 1e5).astype(int),
                np.rint(dot(p, n) * 1e4).astype(int),
                self.mesh.material_indices[unique],
                unique >= self.mesh.static_count,
            )
        )
        found = []
        for row, origin, normal, tri in zip(values, p, n, unique, strict=True):
            key = tuple(row)
            if key not in self.surface_ids:
                self.surface_ids[key] = len(self.planes)
                self.planes.append((origin, normal, tri))
            found.append(self.surface_ids[key])
        return np.array(found)[inverse]

    def trace(self, start, direction, source, destination, radius, reverse, routes):
        history = np.empty((len(start), 0), np.int32)
        for depth in range(4):
            end = start + 440.0 * direction
            hit, t = self.first_hit(start, end)
            if depth:
                # Geometry-only discovery hints. Exact receiver/port transport
                # later recomputes the true finite hits and tests visibility.
                for lo in range(0, len(start), 2048):
                    s = slice(lo, lo + 2048)
                    delta = destination[None] - start[s, None]
                    along = np.einsum("rdi,ri->rd", delta, direction[s])
                    d2 = np.einsum("rdi,rdi->rd", delta, delta) - along**2
                    i, j = np.nonzero(
                        (along >= -radius)
                        & (along <= 440 * t[s, None] + radius)
                        & (d2 < radius**2)
                    )
                    if len(i):
                        choices = history[lo + i]
                        receivers = source[lo + i] if reverse else j
                        if reverse:
                            choices = choices[:, ::-1]
                        for rx, route in zip(receivers, choices, strict=True):
                            if not np.any(route[1:] == route[:-1]):
                                routes[rx].add(tuple(route.tolist()))
            if depth == 3:
                break
            ok = hit >= 0
            if not ok.any():
                break
            hx = hit[ok]
            _, normal = self.geometry(hx)
            reflected = direction[ok] - 2 * dot(direction[ok], normal)[:, None] * normal
            start = start[ok] + (440 * t[ok, None]) * direction[ok] + 8e-5 * reflected
            direction, source = reflected, source[ok]
            history = np.column_stack((history[ok], self.register(hx)))

    def discover(self, base, rx, rays, radius, actor_aims=0, nested=False):
        n = len(rx)
        routes = [set() for _ in range(n)]
        levels = [q for q in (512, 2048) if nested and q < rays] + [rays]
        direction = np.concatenate([fibonacci(q) for q in levels])
        count = len(direction)
        starts = base + self.mesh.probe_offsets[:3]
        self.trace(
            np.repeat(starts, count, axis=0),
            np.tile(direction, (len(starts), 1)),
            np.zeros(len(starts) * count, int),
            rx,
            radius,
            False,
            routes,
        )
        self.trace(
            np.repeat(rx, count, axis=0),
            np.tile(direction, (n, 1)),
            np.repeat(np.arange(n), count),
            starts,
            radius,
            True,
            routes,
        )
        self.discover_actor(base, rx, radius, actor_aims, routes)
        return routes

    def discover_actor(self, base, rx, radius, actor_aims, routes):
        if actor_aims and self.actor:
            # Sample actual body apertures independently of native paths.
            # Aiming a probe is distinct from approving an obstructed leg.
            area = self.mesh.actor_area
            cdf = np.cumsum(area / area.sum())
            chosen = np.searchsorted(cdf, (np.arange(actor_aims) + 0.5) / actor_aims)
            target = self.actor_triangles[chosen].mean(axis=1)
            starts = base + self.mesh.probe_offsets[:3]
            n = len(rx)
            a = np.repeat(starts, len(target), axis=0)
            forward = unit((target - starts[:, None]).reshape(-1, 3))
            self.trace(a, forward, np.zeros(len(a), int), rx, radius, False, routes)
            b = np.repeat(rx, len(target), axis=0)
            backward = unit((target - rx[:, None]).reshape(-1, 3))
            self.trace(
                b,
                backward,
                np.repeat(np.arange(n), len(target)),
                starts,
                radius,
                True,
                routes,
            )

    def locate(self, points, reference_ids, normal):
        """Membership is found through the full scene, including unobserved triangles."""
        a = points - 8e-4 * normal
        b = points + 8e-4 * normal
        found, _ = self.first_hit(a, b)
        valid = found >= 0
        if valid.any():
            rows = np.flatnonzero(valid)
            f, r = found[rows], reference_ids[rows]
            origin, actual = self.geometry(f)
            reference_origin, _ = self.geometry(r)
            valid[rows] = (
                (self.mesh.material_indices[f] == self.mesh.material_indices[r])
                & ((f >= self.mesh.static_count) == (r >= self.mesh.static_count))
                & (np.linalg.norm(actual - normal[rows], axis=1) < 3e-5)
                & (abs(dot(points[rows] - origin, actual)) < 3e-4)
                & (abs(dot(points[rows] - reference_origin, normal[rows])) < 3e-4)
            )
        return found, valid

    def solve_order(self, order, routes, tx, rx, tx_rot, rx_rot, configuration):
        records = [
            (j, route)
            for j, choices in enumerate(routes)
            for route in sorted(choices)
            if len(route) == order
        ]
        if not records:
            return {}, dict(candidate_link_routes=0, finite=0, visible=0)
        ids = np.array([row[1] for row in records], dtype=int)
        u = np.array([row[0] for row in records], dtype=int)
        plane_origin = np.stack([row[0] for row in self.planes])
        plane_normal = np.stack([row[1] for row in self.planes])
        plane_id = np.array([row[2] for row in self.planes])
        packets = []
        finite_count = 0
        chunk = max(1, 120000 // len(tx))
        for i in range(0, len(ids), chunk):
            seq = np.repeat(ids[i : i + chunk], len(tx), axis=0)
            uu = np.repeat(u[i : i + chunk], len(tx))
            tt = np.tile(np.arange(len(tx)), len(ids[i : i + chunk]))
            origins, normals = plane_origin[seq], plane_normal[seq]
            chain, eligible = unfold(tx[tt], rx[uu], origins, normals)
            keep = np.flatnonzero(eligible)
            actual = np.empty(seq.shape, dtype=int)
            for j in range(order):
                chosen, member = self.locate(
                    chain[keep, j + 1], plane_id[seq[keep, j]], normals[keep, j]
                )
                actual[keep, j] = chosen
                keep = keep[member]
            if not len(keep):
                continue
            actual = actual[keep]
            _, normal = self.geometry(actual)
            # Strictly solve on the actual finite triangles after locating the
            # union. Approximate representative planes never reach synthesis.
            chain, finite = stationary(
                tx[tt[keep]], rx[uu[keep]], self.triangles(actual), normal
            )
            finite_count += int(finite.sum())
            selected = np.flatnonzero(finite)
            for j in range(order + 1):
                selected = selected[
                    self.mesh.clear(
                        chain[selected, j], chain[selected, j + 1], self.actor
                    )
                ]
            if not len(selected):
                continue
            tt, uu = tt[keep[selected]], uu[keep[selected]]
            actual, normal, chain = actual[selected], normal[selected], chain[selected]
            field = angular_operands(
                chain,
                normal,
                self.mesh.materials[actual],
                tx_rot[tt],
                rx_rot[uu],
                configuration,
            )
            hits = actual >= self.mesh.static_count
            field.update(
                link=uu * len(tx) + tt,
                actor=hits.any(1),
                actor_only=hits.all(1),
                actor_bounces=hits,
                surface_ids=actual,
                vertices=chain[:, 1:-1],
            )
            packets.append(field)
        field = (
            {k: np.concatenate([part[k] for part in packets]) for k in packets[0]}
            if packets
            else {}
        )
        # Plane grouping may produce identical trajectories close to a
        # quantization boundary. A repeated exact ID chain is synthesized once.
        if field:
            stacked = np.column_stack((field["link"], field["surface_ids"]))
            _, keep = np.unique(stacked, axis=0, return_index=True)
            field = {k: v[np.sort(keep)] for k, v in field.items()}
        return field, dict(
            candidate_link_routes=len(records),
            finite=finite_count,
            visible=int(len(field.get("link", []))),
            actor=int(np.sum(field.get("actor", []))),
        )


def prepare(
    mesh,
    cfg,
    states,
    rays,
    radius,
    *,
    actor_aims=0,
    nested=False,
    orders=(0, 1, 2, 3),
    discovery=None,
):
    rx = np.asarray(states[0]["rx_port_positions"])
    rx_angles = np.asarray(states[0]["rx_port_orientations_rad"])
    identity = str(states[0]["actors"])
    if any(
        not np.array_equal(s["rx_port_positions"], rx)
        or not np.array_equal(s["rx_port_orientations_rad"], rx_angles)
        or str(s["actors"]) != identity
        for s in states
    ):
        raise ValueError("Batch requires shared RX and Actor pose")
    base = np.asarray(cfg["base_stations"][0]["position_m"], dtype=float)
    tick = perf_counter()
    discover = mesh.discover if discovery is None else discovery
    scene, routes, reused = discover(
        states[0], base, rx, rays, radius, actor_aims, nested
    )
    receipt = dict(
        rays_per_origin=rays,
        lower_fibonacci_sets_reused=nested,
        actor_aims_per_origin=actor_aims,
        shared_discovery_reused=reused,
        receiver_radius_m=radius,
        discovery_s=perf_counter() - tick,
        orders={},
    )
    xyz = np.array([s["tx_port_positions"] for s in states])
    angles = np.array([s["tx_port_orientations_rad"] for s in states])
    unique, inv = np.unique(
        np.concatenate((xyz, angles), axis=-1).reshape(-1, 6),
        axis=0,
        return_inverse=True,
    )
    tx, rtx, rrx = unique[:, :3], rotations(unique[:, 3:]), rotations(rx_angles)
    packet = dict(
        inverse=inv.reshape(xyz.shape[:-1]),
        dims=np.array([len(rx), len(tx)]),
        offsets=frequency_offsets(cfg),
        carrier=np.array(cfg["radio"]["carrier_hz"]),
    )
    if 0 in orders:
        uu, tt = (x.ravel() for x in np.indices((len(rx), len(tx))))
        mask = mesh.clear(tx[tt], rx[uu], scene.actor)
        u, t = uu[mask], tt[mask]
        extra = angular_operands(
            np.stack((tx[t], rx[u]), axis=1),
            np.empty((len(u), 0, 3)),
            None,
            rtx[t],
            rrx[u],
            cfg,
        )
        extra["link"] = u * len(tx) + t
        packet.update({f"o0_{k}": v for k, v in extra.items()})
    for order in (k for k in orders if k):
        birth = perf_counter()
        data, row = scene.solve_order(order, routes, tx, rx, rtx, rrx, cfg)
        packet.update({f"o{order}_{k}": v for k, v in data.items()})
        receipt["orders"][str(order)] = dict(**row, seconds=perf_counter() - birth)
    receipt.update(
        geometry_s=perf_counter() - tick, observed_plane_groups=len(scene.planes)
    )
    return packet, receipt
