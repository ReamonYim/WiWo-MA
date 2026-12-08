"""Geometry-only adaptive Town02 aperture atlas and continuous specular transport."""

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np

from nwt_native_support import SpecularFaces
from nwt_production import BASE
from nwt_transport_study import SceneSupport
from pnwo_geometry import Scene as CentroidScene
from wiwo_ma.neural_sim.wave import field, propagation, rotations, slab, unit
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v2.visibility import CompiledVisibility
from wiwo_ma.platform.config import ROOT, frequency_offsets


def dot(left, right):
    return np.einsum("...i,...i->...", left, right)


def frames(triangles):
    a, b, c = np.moveaxis(triangles, 1, 0)
    cross = np.cross(b - a, c - a)
    return unit(cross), np.linalg.norm(cross, axis=1) / 2


def stationary(tx, rx, triangles, normal, margin=0.0):
    """Solve image planes and reject edge misses without clipping the hit."""
    origins = triangles[..., 0, :]
    image = [tx]
    for i in range(triangles.shape[-3]):
        n = normal[..., i, :]
        image.append(
            image[-1] - 2 * dot(image[-1] - origins[..., i, :], n)[..., None] * n
        )
    previous = rx
    points = []
    valid = np.ones(
        np.broadcast_shapes(tx.shape[:-1], rx.shape[:-1], origins.shape[:-2]), bool
    )
    for i in reversed(range(len(image) - 1)):
        o, n = origins[..., i, :], normal[..., i, :]
        ray = image[i + 1] - previous
        denominator = dot(ray, n)
        fraction = np.divide(
            dot(o - previous, n),
            denominator,
            out=np.zeros_like(denominator),
            where=np.abs(denominator) > 1e-10,
        )
        hit = previous + fraction[..., None] * ray
        a, b = triangles[..., i, 1, :] - o, triangles[..., i, 2, :] - o
        d = hit - o
        aa, ab, bb, pa, pb = dot(a, a), dot(a, b), dot(b, b), dot(d, a), dot(d, b)
        det = aa * bb - ab * ab
        u = np.divide(
            bb * pa - ab * pb, det, out=np.full_like(pa, -100.0), where=det > 1e-20
        )
        v = np.divide(
            aa * pb - ab * pa, det, out=np.full_like(pb, -100.0), where=det > 1e-20
        )
        valid &= (
            (fraction > 1e-8)
            & (fraction < 1 - 1e-8)
            & (u >= -1e-7 - margin)
            & (v >= -1e-7 - margin)
            & (u + v <= 1 + 1e-7 + margin)
        )
        points.append(hit)
        previous = hit
    chain = np.broadcast_arrays(tx, *reversed(points), rx)
    for i in range(len(image) - 1):
        o, n = origins[..., i, :], normal[..., i, :]
        valid &= dot(chain[i] - o, n) * dot(chain[i + 2] - o, n) > 0
    return np.stack(chain, axis=-2), valid


def representatives(states, max_receiver_points=18):
    """Deterministic, position-only training probes for an offline atlas."""
    ordered = list(states)
    if len(ordered) > 10:
        ordered = [ordered[i] for i in np.linspace(0, len(ordered) - 1, 10, dtype=int)]
    tx, rx = [], []
    for state in ordered:
        users = np.asarray(state["rx_port_positions"])
        devices = np.asarray(state["tx_port_positions"])
        center = devices.mean(0)
        sample = users[
            np.linspace(
                0, len(users) - 1, min(len(users), max_receiver_points), dtype=int
            )
        ]
        tx.extend(np.broadcast_to(center, sample.shape))
        rx.extend(sample)
    return np.array(tx), np.array(rx)


def rank(triangles, normal, start, end, visible=None):
    """Rank exact finite specular hits at unlabelled design probes."""
    score = np.zeros(len(triangles))
    count = np.zeros(len(triangles), dtype=int)
    for a, b in zip(start, end, strict=True):
        path, valid = stationary(a, b, triangles[:, None], normal[:, None], margin=0.02)
        indices = np.flatnonzero(valid)
        if visible is not None and len(indices):
            points = path[indices]
            indices = indices[
                visible(points[:, 0], points[:, 1])
                & visible(points[:, 1], points[:, 2])
            ]
        if len(indices):
            legs = np.diff(path[indices], axis=1)
            cosine = abs(dot(unit(legs[:, 0]), normal[indices]))
            length = np.linalg.norm(legs, axis=-1).sum(axis=1)
            score[indices] += (0.15 + cosine) / np.maximum(length, 1.0)
            count[indices] += 1
    return score, count


@dataclass
class Patches:
    triangles: np.ndarray
    normal: np.ndarray
    area: np.ndarray
    material: np.ndarray
    actor: np.ndarray
    ids: np.ndarray


class Atlas:
    """One static mesh/BVH and one Actor-local mesh/BVH. No observed paths."""

    clear = CentroidScene.clear

    def __init__(self, cfg, controls, size, scale):
        started = perf_counter()
        self.support = SceneSupport(cfg)
        self.static = self.support.static
        self.carrier = cfg["radio"]["carrier_hz"]
        self.cfg = cfg
        self.size = size
        self.train_tx, self.train_rx = representatives(controls)
        self.probe_offsets = (
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.1, 1.1, 0.0],
                    [-1.1, -1.1, 0.0],
                    [1.0, -1.0, 0.0],
                    [-1.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                ]
            )
            if scale == "full64"
            else np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.1], [-0.1, -0.1, -0.1]])
        )
        vehicle = Vehicle(BASE / "town-assets/vehicle-receipt.json")
        lib = ROOT / "artifacts/neural_sim_v2/libvisibility.so"
        self.actor = (
            CompiledVisibility(vehicle.local_bvh, lib)
            if lib.is_file()
            else vehicle.local_bvh
        )
        material = SpecularFaces(cfg, BASE / "town-assets")
        self.actor_tri = np.concatenate(
            [v[f] for v, f in material.local_vehicle.values()]
        )
        self.actor_normal, self.actor_area = frames(self.actor_tri)
        self.actor_mat = np.concatenate(
            [
                np.broadcast_to(
                    material.vector(
                        material.profiles["nominal"][name.removeprefix("nwt_vehicle_")],
                        material.profiles["nominal"][name.removeprefix("nwt_vehicle_")][
                            "thickness_m"
                        ],
                        0.0,
                    ),
                    (len(f), 4),
                )
                for name, (_, f) in material.local_vehicle.items()
            ]
        )
        self.base_mesh_s = perf_counter() - started
        self.fit_static()
        self.build_s = perf_counter() - started

    def fit_static(self):
        geom = self.support.geom
        pts = np.concatenate((self.train_tx, self.train_rx))
        lo, hi = pts.min(0) - [20, 20, 7], pts.max(0) + [20, 20, 25]
        all_tri = geom.triangles
        # Preserve long road triangles crossing a training region.
        box = np.ones(len(all_tri), bool)
        for axis in range(3):
            box &= (all_tri[:, :, axis].max(1) >= lo[axis]) & (
                all_tri[:, :, axis].min(1) <= hi[axis]
            )
        pool = np.flatnonzero(box)
        n, area = frames(all_tri[pool])
        height = np.minimum(self.train_rx[:, 2], self.train_tx[:, 2])
        middle = (self.train_rx + self.train_tx) / 2
        ground = middle.copy()
        ground[:, 2] = height - 1
        near = np.unique(
            geom.surface_index.query(np.vstack((middle, ground, pts)), k=32)[1]
        )
        shortlist = np.unique(
            np.r_[near, pool[np.argsort(-area, kind="stable")[:35000]]]
        )
        self.shortlist = shortlist
        self.local_signature = None
        normal, area = frames(all_tri[shortlist])
        score, hits = rank(
            all_tri[shortlist], normal, self.train_tx, self.train_rx, self.clear
        )
        self.rankings = {
            "adaptive": shortlist[
                np.lexsort((shortlist, -area, -score, -(hits > 0).astype(int)))
            ],
            "area": pool[np.argsort(-frames(all_tri[pool])[1], kind="stable")],
            "uniform": shortlist[np.random.default_rng(42).permutation(len(shortlist))],
        }
        self.rank_report = dict(
            triangles=len(all_tri),
            eligible_bbox=len(pool),
            screened_triangles=len(shortlist),
            design_links=len(self.train_tx),
            illuminated_with_specular_hit=int((hits > 0).sum()),
        )
        self.rank_report["static_regions"] = [lo.tolist(), hi.tolist()]

    def pose(self, state, size, mode, reference_tx):
        geom = self.support.geom
        actor = state["actors"][0] if state["actors"] else None
        # Reserve a small Actor aperture budget at every refinement level.
        vehicle_count = max(2, size // 8) if actor else 0
        if mode == "local":
            rx = np.asarray(state["rx_port_positions"])
            signature = (reference_tx.tobytes(), rx.tobytes(), str(actor))
            if signature != self.local_signature:
                nearby = np.unique(
                    geom.surface_index.query(np.r_[rx, (rx + reference_tx) / 2], k=48)[
                        1
                    ]
                )
                ids = np.unique(np.r_[self.shortlist, nearby])
                normal, area = frames(geom.triangles[ids])
                targets = np.tile(rx, (3, 1))
                starts = np.repeat(
                    reference_tx + self.probe_offsets[:3], len(rx), axis=0
                )
                score, hits = rank(
                    geom.triangles[ids],
                    normal,
                    starts,
                    targets,
                    lambda a, b: self.clear(a, b, actor),
                )
                self.local_ids = ids[
                    np.lexsort((ids, -area, -score, -(hits > 0).astype(int)))
                ]
                self.local_signature = signature
            ids = self.local_ids[: size - vehicle_count]
        else:
            ids = self.rankings[mode][: size - vehicle_count]
        static = geom.triangles[ids]
        ns, a = frames(static)
        if not actor:
            return Patches(
                static, ns, a, geom.surface_material[ids], np.zeros(len(ids), bool), ids
            ), None
        rot, trans = (
            np.asarray(actor["rotation_matrix"]),
            np.asarray(actor["position_m"]),
        )
        tx = reference_tx
        rx = np.asarray(state["rx_port_positions"])
        local_tx, local_rx = (tx - trans) @ rot, (rx - trans) @ rot
        sample = np.linspace(0, len(rx) - 1, min(len(rx), 20), dtype=int)
        score, hits = rank(
            self.actor_tri,
            self.actor_normal,
            np.broadcast_to(local_tx, local_rx[sample].shape),
            local_rx[sample],
            lambda a, b: self.clear(a @ rot.T + trans, b @ rot.T + trans, actor),
        )
        # Prefer finite illuminated hits, then uncovered large areas so joint
        # Actor/building interactions can use the remaining body geometry.
        index = np.lexsort(
            (np.arange(len(score)), -self.actor_area, -score, -(hits > 0).astype(int))
        )[:vehicle_count]
        return Patches(
            np.concatenate((static, self.actor_tri[index] @ rot.T + trans)),
            np.concatenate((ns, self.actor_normal[index] @ rot.T)),
            np.r_[a, self.actor_area[index]],
            np.r_[geom.surface_material[ids], self.actor_mat[index]],
            np.r_[np.zeros(len(ids), bool), np.ones(len(index), bool)],
            np.r_[ids, -index - 1],
        ), actor

    def active(self, patches, state, order, limit, reference_tx):
        """Use fixed BS envelope probes to cull unlikely higher-order angular blocks."""
        seeds = reference_tx + self.probe_offsets
        rx = np.asarray(state["rx_port_positions"])
        initial = np.arange(len(patches.ids))
        if order == 1:
            return initial[:, None], np.ones((len(initial), len(rx)), bool)
        # Keep geometry-derived Actor leaves as well as leading static apertures.
        static = initial[~patches.actor][: min(limit, 12 if order == 3 else limit)]
        actor = initial[patches.actor][: min(4 if order == 3 else 10, limit)]
        routes = np.array(
            [
                route
                for route in product(np.r_[static, actor], repeat=order)
                if all(a != b for a, b in zip(route, route[1:]))
            ],
            dtype=int,
        ).reshape(-1, order)
        if not len(routes):
            return routes, np.empty((0, len(rx)), bool)
        keep = []
        for first in range(0, len(routes), 128):
            indices = routes[first : first + 128]
            triangles = patches.triangles[indices][:, None, None]
            normals = patches.normal[indices][:, None, None]
            _, possible = stationary(
                seeds[None, :, None], rx[None, None, :], triangles, normals, margin=0.3
            )
            keep.append(possible.any(1))
        active = np.concatenate(keep)
        return routes[active.any(1)], active[active.any(1)]


def angular_operands(chain, normal, materials, rot_tx, rot_rx, cfg):
    """Polarimetric interaction matrices in each actual local plane of incidence."""
    radio = cfg["radio"]
    carrier = radio["carrier_hz"]
    vector = np.diff(chain, axis=1)
    directions = unit(vector)
    index = np.zeros(len(vector), int)
    et = field(
        radio["tx_pattern"], radio["tx_polarization"], index, rot_tx, directions[:, 0]
    )
    er = field(
        radio["rx_pattern"], radio["rx_polarization"], index, rot_rx, -directions[:, -1]
    )
    length = np.linalg.norm(vector, axis=-1).sum(1)
    if not normal.shape[1]:
        return dict(direct=dot(et, er), length=length)
    incoming, outgoing = directions[:, :-1], directions[:, 1:]
    cross = np.cross(incoming, normal)
    alternative = np.cross(incoming, np.eye(3)[np.argmin(abs(incoming), axis=-1)])
    te = unit(
        np.where((np.linalg.norm(cross, axis=-1) < 1e-9)[..., None], alternative, cross)
    )
    ui = np.stack((te, np.cross(incoming, te)), axis=-2)
    uo = np.stack((te, np.cross(outgoing, te)), axis=-2)
    angle = np.abs(dot(incoming, normal))
    coef = np.stack(
        slab(angle, *np.moveaxis(materials[..., :3], -1, 0), carrier), axis=-1
    )
    coef *= np.sqrt(np.maximum(0.0, 1 - materials[..., 3:4] ** 2))
    basis_u = unit(normal * 0 + chain[:, 1:-1] - chain[:, :-2])
    features = np.concatenate(
        (
            np.log1p(materials[..., :2]),
            materials[..., 2:],
            angle[..., None],
            normal,
            basis_u,
        ),
        axis=-1,
    )
    return dict(
        source=np.einsum("nki,ni->nk", ui[:, 0], et),
        receiver=np.einsum("nki,ni->nk", uo[:, -1], er),
        transport=ui[:, 1:] @ uo[:, :-1].swapaxes(-1, -2),
        reflection=coef,
        features=features,
        length=length,
    )


def pack_group(atlas, states, size, mode="adaptive", orders=3, *, configuration=None):
    started = perf_counter()
    first = states[0]
    rx = np.asarray(first["rx_port_positions"])
    angles = np.asarray(first["rx_port_orientations_rad"])
    for state in states:
        if (
            not np.array_equal(state["rx_port_positions"], rx)
            or not np.array_equal(state["rx_port_orientations_rad"], angles)
            or len(state["actors"]) != len(first["actors"])
            or any(
                not np.array_equal(s[k], f[k])
                for s, f in zip(state["actors"], first["actors"], strict=True)
                for k in ("position_m", "rotation_matrix")
            )
        ):
            raise ValueError(
                "Action states must have the same propagation environment and RX"
            )
    config = configuration or atlas.cfg
    reference_tx = np.asarray(config["base_stations"][0]["position_m"], dtype=float)
    if config["radio"] != atlas.cfg["radio"]:
        raise ValueError("A shared atlas requires identical radio configuration")
    prepared, actor = atlas.pose(first, size, mode, reference_tx)
    atlas_time = perf_counter() - started
    xyz = np.array([s["tx_port_positions"] for s in states])
    yaw = np.array([s["tx_port_orientations_rad"] for s in states])
    unique, inverse = np.unique(
        np.concatenate((xyz, yaw), axis=-1).reshape(-1, 6), axis=0, return_inverse=True
    )
    inverse = inverse.reshape(xyz.shape[:-1])
    tx, t_rot, r_rot = unique[:, :3], rotations(unique[:, 3:]), rotations(angles)
    pairs_r, pairs_t = np.indices((len(rx), len(tx)))
    pairs_r, pairs_t = pairs_r.ravel(), pairs_t.ravel()
    dc = atlas.clear(tx[pairs_t], rx[pairs_r], actor)
    tx_r, rx_r = pairs_t[dc], pairs_r[dc]
    chain = np.stack([tx[tx_r], rx[rx_r]], axis=1)
    result = {
        f"o0_{k}": v
        for k, v in angular_operands(
            chain,
            np.empty((len(chain), 0, 3)),
            None,
            t_rot[tx_r],
            r_rot[rx_r],
            atlas.cfg,
        ).items()
    }
    result["o0_link"] = rx_r * len(tx) + tx_r
    result.update(
        inverse=inverse,
        dims=np.array([len(rx), len(tx)]),
        ids=prepared.ids,
        offsets=frequency_offsets(atlas.cfg),
        carrier=np.array(atlas.carrier),
    )
    report = dict(
        atlas_pose_s=atlas_time,
        unique_TX=len(tx),
        patch_ids=prepared.ids.tolist(),
        orders={"0": dict(valid=len(chain), actor=0)},
    )
    for order in range(1, orders + 1):
        start = perf_counter()
        limit = min(28, max(10, size // 3))
        routes, active = atlas.active(prepared, first, order, limit, reference_tx)
        structure_s = perf_counter() - start
        counts = dict(valid=0, actor=0, actor_only=0, routes=len(routes), finite=0)
        packets = {}
        for idx in range(0, len(routes), max(1, 200000 // len(pairs_r))):
            stop = idx + max(1, 200000 // len(pairs_r))
            rts, eligible = routes[idx:stop], active[idx:stop]
            m, pair = np.nonzero(eligible[:, pairs_r])
            u, t = pairs_r[pair], pairs_t[pair]
            rid = rts[m]
            normals, triangles = prepared.normal[rid], prepared.triangles[rid]
            chain, finite = stationary(tx[t], rx[u], triangles, normals)
            selected = np.flatnonzero(finite)
            counts["finite"] += len(selected)
            for j in range(order + 1):
                selected = selected[
                    atlas.clear(chain[selected, j], chain[selected, j + 1], actor)
                ]
            if not len(selected):
                continue
            idx_route = rid[selected]
            actor_mask = prepared.actor[idx_route]
            data = angular_operands(
                chain[selected],
                normals[selected],
                prepared.material[idx_route],
                t_rot[t[selected]],
                r_rot[u[selected]],
                atlas.cfg,
            )
            data.update(
                link=u[selected] * len(tx) + t[selected],
                actor=actor_mask.any(1),
                actor_only=actor_mask.all(1),
                actor_bounces=actor_mask,
                surface_ids=prepared.ids[idx_route],
            )
            for key, value in data.items():
                packets.setdefault(key, []).append(value)
            counts["valid"] += len(selected)
            counts["actor"] += int(actor_mask.any(1).sum())
            counts["actor_only"] += int(actor_mask.all(1).sum())
        result.update({f"o{order}_{k}": np.concatenate(v) for k, v in packets.items()})
        report["orders"][str(order)] = dict(
            **counts,
            geometry_only_structure_s=structure_s,
            seconds=perf_counter() - start,
        )
    report["geometry_s"] = perf_counter() - started
    return result, report


def physical(packet, classes=False, paired=False):
    """Use unfolded total length for ray-tube spreading, once per chain."""
    nr, nt = packet["dims"]
    offsets, carrier = packet["offsets"], packet["carrier"]
    inverse = packet["inverse"]
    if paired:
        ports = np.arange(inverse.shape[1])
        weights = np.zeros((len(inverse) - 1, len(ports), nt))
        weights[:, ports, inverse[0]] -= 1.0
        for i, mapping in enumerate(inverse[1:]):
            weights[i, ports, mapping] += 1.0
    fields = {}
    for order in range(4):
        prefix = f"o{order}_"
        shapes = (nr * nt, len(offsets))
        buffer = np.zeros(shapes, complex)
        actor = np.zeros(shapes, complex)
        one_actor = np.zeros(shapes, complex)
        if prefix + "link" in packet:
            surface = {
                k.removeprefix(prefix): v
                for k, v in packet.items()
                if k.startswith(prefix)
            }
            scalar = surface.get("direct")
            if order:
                wave = surface["source"]
                for i in range(order):
                    if i:
                        wave = (surface["transport"][:, i - 1] @ wave[..., None])[
                            ..., 0
                        ]
                    wave = wave * surface["reflection"][:, i]
                scalar = dot(surface["receiver"], wave)
            path = scalar[:, None] * propagation(surface["length"], carrier, offsets)
            np.add.at(buffer, surface["link"], path)
            if classes and order:
                pick = surface["actor"]
                np.add.at(actor, surface["link"][pick], path[pick])
                pick = surface["actor_only"]
                np.add.at(one_actor, surface["link"][pick], path[pick])
        readout = buffer.reshape(nr, nt, -1)
        if paired:
            fields[f"o{order}"] = np.einsum(
                "apn,rnf->arpf", weights, readout, optimize=True
            )
        else:
            fields[f"o{order}"] = readout[:, inverse].transpose(1, 0, 2, 3)
        if classes and order:
            fields[f"vehicle_{order}"] = actor.reshape(nr, nt, -1)[
                :, inverse
            ].transpose(1, 0, 2, 3)
            fields[f"vehicle_only_{order}"] = one_actor.reshape(nr, nt, -1)[
                :, inverse
            ].transpose(1, 0, 2, 3)
    return fields
