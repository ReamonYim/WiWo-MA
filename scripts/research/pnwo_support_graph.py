"""Geometry-only local surface chains and an exact finite-path verifier."""

from collections import defaultdict
from time import perf_counter

import numpy as np

from pnwo_high_order import Scene, unfold
from pnwo_v2_geometry import dot
from pnwo_spatial_transport import scalar
from wiwo_ma.neural_sim.wave import propagation, rotations, unit
from wiwo_ma.platform.config import frequency_offsets

BUDGET = 8
TOLERANCE_M = 0.025


def ray_points(p, n):
    return p - 6e-4 * n, p + 6e-4 * n


def past_routes(scene, catalog, keys, state):
    # Only real observed ports can seed the online bank.
    aged = catalog.pose(state)
    ptr = defaultdict(list)
    for (u, _, tx), word in keys:
        if tx % 4 in (0, 3) and word and all(x[2] == 1 for x in word):
            ptr[u].append(word)
    identities = sorted(
        {vertex for seq in ptr.values() for word in seq for vertex in word}
    )
    mapped = {}
    for name in sorted({x[0] for x in identities}):
        matching = [x for x in identities if x[0] == name]
        ids = np.array([x[1] for x in matching])
        triangles, _ = catalog.triangles(name, ids, aged)
        point = triangles.mean(1)
        normal = unit(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            )
        )
        hits, _ = scene.first_hit(*ray_points(point, normal))
        good = np.flatnonzero(hits >= 0)
        planes = scene.register(hits[good])
        mapped.update((matching[i], int(j)) for i, j in zip(good, planes, strict=True))
    history = []
    for u in range(40):
        history.append(
            {
                tuple(mapped[x] for x in word)
                for word in ptr.get(u, [])
                if all(x in mapped for x in word)
            }
        )
    return history


def singleton_scores(scene, u, tx, ids):
    o, normals = scene.geometry(ids)
    hits, valid = unfold(
        np.broadcast_to(tx, (len(ids), 3)),
        np.broadcast_to(u, (len(ids), 3)),
        o[:, None],
        normals[:, None],
    )
    center = scene.triangles(ids).mean(1)
    travel = np.linalg.norm(center - tx, axis=-1) + np.linalg.norm(center - u, axis=-1)
    error = np.linalg.norm(hits[:, 1] - center, axis=-1)
    merit = -np.log1p(travel) - np.log1p(error) / 2 + 2 * valid
    return merit


class CandidateGraph:
    def __init__(self, mesh, catalog):
        self.mesh = mesh
        self.catalog = catalog
        self.vehicle_ids = None

    def propose(self, states, control_keys):
        start = perf_counter()
        state = states[0]
        scene = Scene(self.mesh, state["actors"][0])
        tx = np.asarray(state["tx_port_positions"], float)
        rx = np.asarray(state["rx_port_positions"], float)
        p = tx.mean(0)
        previous = past_routes(scene, self.catalog, control_keys, state)
        if self.vehicle_ids is None:
            area = self.mesh.actor_area
            distribution = np.cumsum(area / area.sum())
            self.vehicle_ids = (
                np.unique(np.searchsorted(distribution, (np.arange(128) + 0.5) / 128))
                + self.mesh.static_count
            )
        car = self.vehicle_ids
        ground = (rx + p[None]) / 2
        z = ground.copy()
        z[:, 2] -= 12.0
        start_down = ground.copy()
        start_down[:, 2] += 2.0
        ground_hit, _ = scene.first_hit(start_down, z)
        kd = self.mesh.support.geom.surface_index
        nearest = kd.query(
            np.stack((rx, ground, np.broadcast_to(p, rx.shape)), axis=1).reshape(-1, 3),
            k=12,
        )[1]
        nearest = nearest.reshape(40, -1)
        rows = []
        for u in range(40):
            static = np.unique(np.r_[nearest[u], ground_hit[u]])
            static = static[static >= 0]
            st = static[
                np.argsort(-singleton_scores(scene, rx[u], p, static), kind="stable")[
                    :9
                ]
            ]
            ac = car[
                np.argsort(-singleton_scores(scene, rx[u], p, car), kind="stable")[:14]
            ]
            st, ac = [list(dict.fromkeys(scene.register(x).tolist())) for x in (st, ac)]
            proposals = {(x,) for x in st + ac}
            # Actor-local graph edges generate chains even when no current
            # anchor contains a reflection from that Actor surface.
            proposals.update((a, b) for a in ac[:7] for b in st[:4])
            proposals.update((b, a) for a in ac[:7] for b in st[:4])
            proposals.update((b, a, c) for a in ac[:4] for b in st[:3] for c in st[:3])
            proposals.update((b, c) for b in st[:4] for c in st[:4] if b != c)
            proposals.difference_update(previous[u])
            rows.extend((u, word) for word in sorted(proposals))
        self.scene = scene
        self.history = previous
        self.rows = rows
        self.states = states
        self.feature_s = perf_counter() - start
        self.raw, self.physics, self.rank = self.features()
        self.feature_s = perf_counter() - start
        return self

    def features(self):
        n = len(self.rows)
        state = self.states[0]
        tx = np.asarray(state["tx_port_positions"], float)
        p = tx.mean(0)
        rx = np.asarray(state["rx_port_positions"], float)
        actor = state["actors"][0]
        origin = np.asarray(actor["position_m"], float)
        rotation = np.asarray(actor["rotation_matrix"], float)
        velocity = np.asarray(actor["velocity_m_s"], float)
        origin_table = np.array([o for o, _, _ in self.scene.planes])
        normal_table = np.array([no for _, no, _ in self.scene.planes])
        tri_table = np.array([t for _, _, t in self.scene.planes])
        center_table = self.scene.triangles(tri_table).mean(1)
        raw = np.zeros((n, 54), np.float32)
        changes = np.asarray([x["tx_port_positions"] for x in self.states], float) - tx
        angles = np.asarray([x["tx_port_orientations_rad"] for x in self.states], float)
        raw[:, 48:51] = abs(changes).max((0, 1)) / 0.02
        raw[:, 51:54] = abs(angles - angles[:1]).max((0, 1)) / 0.02
        physics = np.zeros((n, 9), np.float32)
        score = np.zeros(n)
        for order in (1, 2, 3):
            select = np.array(
                [i for i, (_, w) in enumerate(self.rows) if len(w) == order]
            )
            if not len(select):
                continue
            dest = np.array([self.rows[i][0] for i in select])
            words = np.array([self.rows[i][1] for i in select])
            ids = tri_table[words]
            xyz = center_table[words]
            normal = normal_table[words]
            law = self.mesh.materials[ids]
            per = np.concatenate(
                (
                    (xyz - origin) @ rotation / 30,
                    normal @ rotation,
                    np.log1p(law[..., :2]) / 8,
                    (ids >= self.mesh.static_count)[..., None],
                    law[..., 2:],
                ),
                axis=-1,
            )
            raw[select, : order * 11] = per.reshape(len(select), -1)
            raw[select, 33:45] = np.column_stack(
                (
                    (rx[dest] - origin) @ rotation / 50,
                    np.broadcast_to((p - origin) @ rotation / 50, (len(select), 3)),
                    np.broadcast_to(velocity @ rotation / 15, (len(select), 3)),
                    (rx[dest] - p) / 100,
                )
            )
            raw[select, 45 + order - 1] = 1
            chain, valid = unfold(
                np.broadcast_to(p, (len(select), 3)),
                rx[dest],
                origin_table[words],
                normal,
            )
            span = np.linalg.norm(np.diff(chain, axis=1), axis=-1)
            finite = np.isfinite(chain).all((1, 2))
            distance = np.linalg.norm(chain[:, 1:-1] - xyz, axis=-1).clip(0, 1e4)
            travel = span.sum(1).clip(0, 1e4)
            first = unit(chain[:, 1] - chain[:, 0])
            # Infinite-plane closure is a cheap scoring feature, never a
            # substitute for real finite support or segment visibility.
            angle = np.abs(dot(unit(np.diff(chain, axis=1)[:, :-1]), normal))
            stability = angle.min(1)
            physics[select] = np.column_stack(
                (
                    valid & finite,
                    np.log1p(travel) / 8,
                    np.log1p(distance.mean(1)) / 8,
                    np.log1p(distance.max(1)) / 8,
                    stability,
                    first,
                    (ids >= self.mesh.static_count).mean(axis=1),
                )
            )
            score[select] = (
                6 * valid
                - np.log1p(travel)
                - 1.4 * np.log1p(distance.mean(1))
                - 0.7 * (order - 1)
            )
        return (
            np.nan_to_num(raw),
            np.nan_to_num(physics).astype(np.float32),
            np.nan_to_num(score),
        )

    def selected(self, ordering, budget=BUDGET):
        routes = [set(st) for st in self.history]
        count = np.zeros(40, int)
        choices = []
        for idx in np.argsort(-ordering, kind="stable"):
            u, word = self.rows[idx]
            if count[u] < budget:
                routes[u].add(word)
                choices.append(int(idx))
                count[u] += 1
        return routes, choices


def endpoints(states):
    tx = np.asarray([s["tx_port_positions"] for s in states], float)
    rx = np.asarray(states[0]["rx_port_positions"], float)
    angles = np.asarray([s["tx_port_orientations_rad"] for s in states], float)
    common = np.concatenate((tx, angles), axis=2)
    unique, inverse = np.unique(common.reshape(-1, 6), axis=0, return_inverse=True)
    r0 = rotations(unique[:, 3:])
    r1 = rotations(np.asarray(states[0]["rx_port_orientations_rad"], float))
    return unique[:, :3], rx, r0, r1, inverse.reshape(len(states), 64)


def validated(scene, routes, states, cfg):
    t = perf_counter()
    tx, rx, rot_tx, rot_rx, pos = endpoints(states)
    counts = []
    blocks = []
    for order in (1, 2, 3):
        operands, count = scene.solve_order(order, routes, tx, rx, rot_tx, rot_rx, cfg)
        counts.append(count)
        if not operands:
            continue
        u, ix = np.divmod(operands["link"], len(tx))
        z = scalar(operands, order).astype(complex)
        length = operands["length"]
        gain = z * propagation(length, cfg["radio"]["carrier_hz"], np.zeros(1))[:, 0]
        bones = np.zeros((len(ix), 3, 3))
        bones[:, :order] = operands["vertices"]
        # The portable bank retains all solved operands independently of any
        # native complex target coefficient.
        blocks.append(
            dict(
                u=u,
                tx=ix,
                order=np.full(len(ix), order),
                actor=operands["actor"],
                points=bones,
                plane=np.pad(
                    scene.register(operands["surface_ids"]),
                    ((0, 0), (0, 3 - order)),
                    constant_values=-1,
                ),
                gain=gain,
                length=length,
            )
        )
    fields = (
        {k: np.concatenate([x[k] for x in blocks]) for k in blocks[0]} if blocks else {}
    )
    flat = [(u, w) for u, rs in enumerate(routes) for w in rs]
    return (
        fields,
        pos,
        dict(
            seconds=perf_counter() - t,
            counts=counts,
            candidates=len(flat),
            candidate_port_checks=len(flat) * len(tx),
        ),
    )


def synthesize(bank, pos, cfg, states, mesh, *, compact=False):
    from pnwo_v2_geometry import angular_operands

    t = perf_counter()
    freq = frequency_offsets(cfg)
    fc = cfg["radio"]["carrier_hz"]
    tx, rx, tx_r, rx_r, _ = endpoints(states)
    n = len(tx)
    h = np.zeros((len(rx), n, len(freq)), complex)
    if bank:
        bins = bank["gain"][:, None] * np.exp(
            -2j * np.pi * bank["length"][:, None] / 299792458.0 * freq
        )
        np.add.at(h, (bank["u"], bank["tx"]), bins)
    # LOS is checked independently and used by every geometric comparator.
    rr = np.repeat(np.arange(len(rx)), n)
    tt = np.tile(np.arange(n), len(rx))
    mask = mesh.clear(tx[tt], rx[rr], states[0]["actors"][0])
    rr, tt = rr[mask], tt[mask]
    chain = np.stack((tx[tt], rx[rr]), axis=1)
    direct = angular_operands(
        chain, np.empty((len(tt), 0, 3)), None, tx_r[tt], rx_r[rr], cfg
    )
    h[rr, tt] += direct["direct"][:, None] * propagation(direct["length"], fc, freq)
    return (h if compact else h[:, pos].transpose(1, 0, 2, 3)), perf_counter() - t
