"""Vectorized finite specular transport for the frozen V/V production corpus."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from nwt_proposal import Memory, compact_context
from wiwo_ma.neural_sim.geometry import image_path
from wiwo_ma.neural_sim.wave import field, propagation, reflect, rotations, unit
from wiwo_ma.neural_sim_v2.visibility import CompiledVisibility
from wiwo_ma.platform.config import ROOT


@dataclass
class Prepared:
    variants: np.ndarray
    features: np.ndarray


def top_links(scores, links, limit):
    """The original stable global order with a separate quota for each link."""
    if not len(scores):
        return np.empty(0, int)
    order = np.argsort(-scores, kind="stable")
    grouped = np.argsort(links[order], kind="stable")
    sorted_links = links[order[grouped]]
    starts = np.maximum.accumulate(np.where(np.r_[True, np.diff(sorted_links) != 0], np.arange(len(order)), 0))
    return order[np.sort(grouped[(np.arange(len(order)) - starts) < limit])]


class BatchMemory(Memory):
    def __init__(self, anchors, vehicle, workers=1):
        started = perf_counter()
        super().__init__(anchors, vehicle)
        if (self.shape[1] != 1 or self.radio["tx_pattern"] != "tr38901" or self.radio["rx_pattern"] != "iso"
                or any(self.radio[f"{side}_polarization"] != "V" for side in ("tx", "rx"))):
            raise ValueError("Accelerated finite transport expects the frozen single-RX V/V corpus")
        self.variants = [f for variants in self.families.values() for f in variants]
        self.count = np.array([len(f.members) for f in self.variants])
        self.families_index = np.repeat(np.arange(len(self.families)), [len(v) for v in self.families.values()])
        self.groups = list(anchors)
        self.anchor_context = np.stack([compact_context(row[1]) for row in anchors.values()])
        self.group_indices = np.array([self.groups.index(f.group) for f in self.variants])
        self.keys = [str(f.identity) for f in self.variants]
        self.rays = [f.members[0] for f in self.variants]
        self.u, self.r, self.t = np.array([f.identity[0][0] for f in self.variants]).T
        self.links = self.u * self.shape[2] + self.t
        self.depth = np.array([len(f.faces) for f in self.variants])
        self.starts = np.stack([r.points[0] for r in self.rays])
        self.ends = np.stack([r.points[-1] for r in self.rays])
        self.centers = np.stack([r.points[1:-1].mean(0) if n else np.zeros(3)
                                 for n, r in zip(self.depth, self.rays, strict=True)])
        self.material_feature = np.stack([np.log1p(np.mean([s.material[:3] for s in f.faces], axis=0))
                                          if f.faces else np.zeros(3) for f in self.variants])
        self.length_feature = np.array([r.length / 25 for r in self.rays])
        self.power_feature = np.log([max(f.power, 1e-30) for f in self.variants])
        self.multi = np.array([any(len(s.triangles) != 1 for s in f.faces) for f in self.variants])
        self.faces = {}
        for k in range(1, int(self.depth.max()) + 1):
            selected = np.flatnonzero((self.depth == k) & ~self.multi)
            if not len(selected):
                continue
            rows = [self.variants[i].faces for i in selected]
            mapping = np.full(len(self.variants), -1)
            mapping[selected] = np.arange(len(selected))
            self.faces[k] = (mapping, np.array([[s.triangles[0] for s in row] for row in rows]),
                             np.array([[s.normal for s in row] for row in rows]),
                             np.array([[s.material for s in row] for row in rows]))
        library = ROOT / "artifacts/neural_sim_v2/libvisibility.so"
        self.threads = ThreadPoolExecutor(max_workers=workers) if workers > 1 and library.is_file() else None
        self.workers = workers
        self.actor_bvh = CompiledVisibility(vehicle.local_bvh, library) if library.is_file() else vehicle.local_bvh
        self.initialization_s = perf_counter() - started

    def close(self):
        if self.threads:
            self.threads.shutdown()

    def prepare(self, state, mode="union", exclude=None):
        x = compact_context(state)
        distance = np.linalg.norm(self.anchor_context - x, axis=1)
        near = sorted((d, g) for g, d in zip(self.groups, distance, strict=True) if g != exclude)
        if mode in ("single", "nearest"):
            near = near[:1 if mode == "single" else 2]
        allowed = np.isin(self.group_indices, [self.groups.index(g) for _, g in near])
        pick = np.flatnonzero(allowed)
        if not len(pick):
            return Prepared(pick, np.empty((0, 27)))
        dist = distance[self.group_indices[pick]]
        # lexsort is stable. Variant ties keep the original insertion order.
        keys = (dist, self.families_index[pick]) if mode != "union" else (dist, -self.count[pick], self.families_index[pick])
        pick = pick[np.lexsort(keys)]
        fidx = self.families_index[pick]
        pick = pick[np.r_[True, np.diff(fidx) != 0]]
        tx, rx = self.endpoints_for(state, pick)
        actor = state["actors"]
        middle = np.where(self.depth[pick, None] != 0, self.centers[pick], (tx + rx) / 2)
        delta = (np.asarray(actor[0]["position_m"]) - middle) / 10 if actor else np.zeros_like(middle)
        velocity = np.asarray(actor[0]["velocity_m_s"]) / 15 if actor else np.zeros(3)
        angles = np.asarray(state["tx_port_orientations_rad"])[self.t[pick]]
        return Prepared(pick, np.column_stack((
            (tx-self.starts[pick])/10, (rx-self.ends[pick])/10, (rx-tx)/25, delta,
            np.broadcast_to(velocity, tx.shape), angles, self.material_feature[pick],
            self.depth[pick], np.log1p(self.count[pick]), self.length_feature[pick], self.power_feature[pick],
            distance[self.group_indices[pick]], np.full(len(pick), bool(actor)),
        )))

    def endpoints_for(self, state, pick):
        expected = np.c_[np.arange(self.shape[0]), np.zeros((self.shape[0], 2), int)]
        if not np.array_equal(state["rx_port_map"], expected):
            raise ValueError("Unexpected native RX order")
        # The platform exports canonical Float32 port coordinates. Promote
        # those samples before forming any difference or performing geometry.
        return (np.asarray(state["tx_port_positions"],dtype=np.float64)[self.t[pick]],
                np.asarray(state["rx_port_positions"],dtype=np.float64)[self.u[pick]])

    def _blocked(self, start, end, actors):
        if self.threads and len(start) >= 1024:
            parts = np.array_split(np.arange(len(start)), self.workers)
            result = np.concatenate(list(self.threads.map(lambda ix: self.scene.static.blocked(start[ix], end[ix]), parts)))
        else:
            result = self.scene.static.blocked(start, end)
        keep = np.flatnonzero(~result)
        for actor in actors:
            center, rotation = np.asarray(actor["position_m"]), np.asarray(actor["rotation_matrix"])
            result[keep] |= self.actor_bvh.blocked((start[keep]-center)@rotation, (end[keep]-center)@rotation)
            keep = np.flatnonzero(~result)
        return result

    def wave_packets(self, state, pick):
        """Check finite supports and prepare Float64 operands for valid paths."""
        begin = perf_counter()
        tx, rx = self.endpoints_for(state, pick)
        tx_rot = rotations(np.asarray(state["tx_port_orientations_rad"],dtype=np.float64))
        rx_rot = rotations(np.asarray(state["rx_port_orientations_rad"],dtype=np.float64))
        valid = np.zeros(len(pick), bool)
        packets = []
        times = dict(intersections_s=0., visibility_s=0.)
        for order in sorted(set(self.depth[pick])):
            for multi in (False, True):
                index = np.flatnonzero((self.depth[pick] == order) & (self.multi[pick] == multi))
                if not len(index):
                    continue
                chosen = pick[index]
                t = perf_counter()
                if multi:
                    rows = [image_path(tx[i:i+1], rx[i:i+1], self.variants[pick[i]].faces) for i in index]
                    points = np.array([np.concatenate(p) for p, _ in rows])
                    in_face = np.array([v[0] for _, v in rows])
                    normals = np.array([[s.normal for s in self.variants[j].faces] for j in chosen])
                    materials = np.array([[s.material for s in self.variants[j].faces] for j in chosen])
                elif order:
                    first, tri, normals, materials = self.faces[order]
                    row = first[chosen]
                    normals, materials = normals[row], materials[row]
                    points, in_face = intersections(tx[index], rx[index], tri[row], normals)
                else:
                    points = np.stack((tx[index], rx[index]), axis=1)
                    in_face = np.ones(len(index), bool)
                    normals = np.empty((len(chosen), 0, 3))
                    materials = np.empty((len(chosen), 0, 4))
                times["intersections_s"] += perf_counter()-t
                t = perf_counter()
                p = points[in_face]
                free = ~self._blocked(p[:, :-1].reshape(-1,3), p[:, 1:].reshape(-1,3),
                                      state["actors"]).reshape(len(p), order+1).any(1) if len(p) else np.empty(0,bool)
                selected = np.flatnonzero(in_face)[free]
                valid[index[selected]] = True
                times["visibility_s"] += perf_counter()-t
                if len(selected):
                    operands = dict(legs=np.diff(points[selected],axis=1),normals=normals[selected],
                                    materials=materials[selected],tx=tx_rot[self.t[chosen[selected]]],
                                    rx=rx_rot[self.u[chosen[selected]]])
                    packets.append((index[selected],operands))
        times["geometry_wall_s"] = perf_counter()-begin
        return packets,valid,times

    def waves(self, state, pick, tensor=None):
        """Return valid mask and per-family complex fields, in input order."""
        begin = perf_counter()
        packets,valid,times = self.wave_packets(state,pick)
        values = np.zeros((len(pick), self.shape[-1]), np.complex128)
        fields = perf_counter()
        for rows,operands in packets:
            wave = dict(**operands,carrier=np.asarray(self.carrier,dtype=np.float64),
                        offsets=np.asarray(self.offsets,dtype=np.float64))
            values[rows] = wave_cpu(self.radio,wave) if tensor is None else tensor("wave",**wave)["H"]
        times["fields_s"] = perf_counter()-fields
        times["total_s"] = perf_counter()-begin
        return values, valid, times


def intersections(tx, rx, triangles, normal):
    origin = triangles[:, :, 0]
    dot = lambda a, b: np.sum(a*b, axis=-1)
    images = [tx]
    n = triangles.shape[1]
    for i in range(n):
        images.append(images[-1]-2*dot(images[-1]-origin[:, i], normal[:, i])[:, None]*normal[:, i])
    previous = rx
    points = []
    valid = np.ones(len(tx), bool)
    for i in reversed(range(n)):
        vector = images[i+1]-previous
        denominator = dot(vector, normal[:, i])
        fraction = np.divide(dot(origin[:, i]-previous, normal[:, i]), denominator,
                             out=np.zeros(len(tx)), where=abs(denominator)>1e-10)
        p = previous+fraction[:, None]*vector
        a, b = triangles[:, i, 1]-origin[:, i], triangles[:, i, 2]-origin[:, i]
        d = p-origin[:, i]
        aa, ab, bb, pa, pb = dot(a,a), dot(a,b), dot(b,b), dot(d,a), dot(d,b)
        det = aa*bb-ab**2
        u, v = (bb*pa-ab*pb)/det, (aa*pb-ab*pa)/det
        valid &= (fraction>1e-8)&(fraction<1-1e-8)&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
        points.append(p)
        previous = p
    chain = [tx,*reversed(points),rx]
    for i in range(n):
        valid &= dot(chain[i]-origin[:, i], normal[:, i])*dot(chain[i+2]-origin[:, i], normal[:, i])>0
    return np.stack(chain, axis=1), valid


def wave_cpu(radio, operands):
    legs = operands["legs"]
    directions = unit(legs)
    ports = np.zeros(len(legs), int)
    tx = field(radio["tx_pattern"], "V", ports, operands["tx"], directions[:, 0])
    rx = field(radio["rx_pattern"], "V", ports, operands["rx"], -directions[:, -1])
    for i in range(len(operands["normals"][0])):
        tx = reflect(tx, directions[:, i], directions[:, i+1], operands["normals"][:, i],
                     operands["materials"][:, i], operands["carrier"])
    length = np.linalg.norm(legs, axis=-1).sum(axis=1)
    return np.sum(tx*rx, axis=-1)[:, None]*propagation(length, operands["carrier"], operands["offsets"])


def aggregate(values, links, shape, tensor=None):
    if tensor is not None:
        return tensor("aggregate", values=values, links=links, shape=np.asarray(shape))["H"]
    h = np.zeros((int(np.prod(shape[:-1])),shape[-1]), np.complex128)
    np.add.at(h, links, values)
    return h.reshape(shape)
