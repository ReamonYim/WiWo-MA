"""Finite triangle geometry, visibility and image-source candidates."""
from dataclasses import dataclass
from itertools import product
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from wiwo_ma.platform.itu_catalog import load_catalog, material_parameters
from wiwo_ma.platform.scene_geometry import load_display_meshes, scene_xml
from .wave import unit


@dataclass(frozen=True)
class Surface:
    triangles: np.ndarray
    normal: np.ndarray
    material: np.ndarray

    @property
    def origin(self):
        return self.triangles[0, 0]


def segment_hits(start, end, triangles, *, epsilon=2e-5):
    """Möller–Trumbore on finite open segments, in double precision."""
    if not len(triangles):
        return np.zeros(len(start), dtype=bool)
    direction = (end-start)[:, None, :]
    v0 = triangles[:, 0]
    edge1 = triangles[:, 1]-v0
    edge2 = triangles[:, 2]-v0
    p = np.cross(direction, edge2)
    det = np.sum(edge1*p, axis=-1)
    inverse = np.divide(1., det, out=np.zeros_like(det), where=abs(det)>1e-12)
    delta = start[:, None, :]-v0
    u = np.sum(delta*p, axis=-1)*inverse
    q = np.cross(delta, edge1)
    v = np.sum(direction*q, axis=-1)*inverse
    fraction = np.sum(edge2*q, axis=-1)*inverse
    margin = epsilon/np.maximum(np.linalg.norm(end-start, axis=-1), epsilon)
    return np.any((u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&
                  (fraction>margin[:, None])&(fraction<1-margin[:, None]), axis=1)


class Visibility:
    """Cache a static median-split BVH. Dynamic boxes use a separate test."""
    def __init__(self, triangles, leaf_size=48):
        self.triangles = triangles
        self.nodes = []
        centers = triangles.mean(axis=1)
        minimum = triangles.min(axis=1)
        maximum = triangles.max(axis=1)

        def build(indices):
            low, high = minimum[indices].min(0), maximum[indices].max(0)
            index = len(self.nodes)
            self.nodes.append(None)
            if len(indices)<=leaf_size:
                self.nodes[index] = (low, high, indices, ())
            else:
                axis = int(np.argmax(high-low))
                middle = len(indices)//2
                order = indices[np.argpartition(centers[indices, axis], middle)]
                left, right = build(order[:middle]), build(order[middle:])
                self.nodes[index] = (low, high, None, (left, right))
            return index

        if len(triangles):
            build(np.arange(len(triangles), dtype=np.int32))

    def blocked(self, start, end):
        result = np.zeros(len(start), dtype=bool)
        if not self.nodes:
            return result
        direction = end-start
        parallel = abs(direction)<1e-15
        inverse = np.divide(1., direction, out=np.zeros_like(direction), where=~parallel)
        pending = [(0, np.arange(len(start)))]
        while pending:
            node, indices = pending.pop()
            low, high, triangles, children = self.nodes[node]
            indices = indices[~result[indices]]
            origins = start[indices]
            a = (low-origins)*inverse[indices]
            b = (high-origins)*inverse[indices]
            inside = np.all(~parallel[indices] | ((origins>=low)&(origins<=high)), axis=1)
            near = np.where(parallel[indices], -np.inf, np.minimum(a,b)).max(axis=1)
            far = np.where(parallel[indices], np.inf, np.maximum(a,b)).min(axis=1)
            indices = indices[inside & (np.maximum(near,0)<=np.minimum(far,1))]
            if not len(indices):
                continue
            if triangles is not None:
                for batch in np.array_split(indices, max(1, (len(indices)+511)//512)):
                    result[batch] = segment_hits(start[batch], end[batch], self.triangles[triangles])
            else:
                pending.extend((child, indices) for child in children)
        return result


def planes(triangles, material):
    """Group coplanar triangles with shared material without filling holes."""
    raw = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    length = np.linalg.norm(raw, axis=-1)
    groups = {}
    for i in np.flatnonzero(length>1e-10):
        normal = raw[i]/length[i]
        normal *= np.sign(normal[np.argmax(abs(normal))])
        key = tuple(np.round(np.r_[normal, normal@triangles[i,0]], 7))
        groups.setdefault(key, []).append(i)
    return [Surface(triangles[indices], unit(np.array(key[:3])), material)
            for key, indices in groups.items()]


def point_in_triangles(point, surface):
    tri = surface.triangles
    a, b = tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
    p = point[:,None,:]-tri[:,0]
    aa, ab, bb = np.sum(a*a,axis=-1), np.sum(a*b,axis=-1), np.sum(b*b,axis=-1)
    pa, pb = np.sum(p*a,axis=-1), np.sum(p*b,axis=-1)
    det = aa*bb-ab**2
    u, v = (bb*pa-ab*pb)/det, (aa*pb-ab*pa)/det
    return np.any((u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7), axis=1)


def image_path(tx, rx, surfaces):
    """Reflect source images forward, intersect planes in reverse order."""
    images = [tx]
    for surface in surfaces:
        images.append(images[-1]-2*((images[-1]-surface.origin)@surface.normal)[:,None]*surface.normal)
    previous = rx
    points = []
    valid = np.ones(len(tx), dtype=bool)
    for i in reversed(range(len(surfaces))):
        surface = surfaces[i]
        vector = images[i+1]-previous
        denominator = vector@surface.normal
        fraction = np.divide((surface.origin-previous)@surface.normal, denominator,
                             out=np.zeros(len(tx)), where=abs(denominator)>1e-10)
        point = previous + fraction[:,None]*vector
        valid &= (fraction>1e-8)&(fraction<1-1e-8)&point_in_triangles(point,surface)
        points.append(point)
        previous = point
    chain = [tx,*reversed(points),rx]
    for i,surface in enumerate(surfaces):
        valid &= ((chain[i]-surface.origin)@surface.normal)*(
                  (chain[i+2]-surface.origin)@surface.normal)>0
    return chain, valid


class Geometry:
    def __init__(self, config, candidate_limit=6):
        self.config = config
        self.limit = int(candidate_limit)
        if self.limit<1:
            raise ValueError("At least one candidate surface is required")
        self.catalog = load_catalog()
        self.carrier = config["radio"]["carrier_hz"]
        path = scene_xml(config["scene"])
        xml = ET.parse(path).getroot()
        materials = {}
        for node in xml.findall("bsdf"):
            kind = node.find("string[@name='type']")
            if node.get("type") != "itu-radio-material" or kind is None:
                continue
            thickness = 0.1
            d = node.find("float[@name='thickness']")
            s = node.find("float[@name='scattering_coefficient']")
            materials[node.get("id")] = self.material(kind.get("value"),
                thickness if d is None else float(d.get("value")), 0. if s is None else float(s.get("value")))
        meshes,_ = load_display_meshes(str(path))
        override = config["scene"].get("material_override")
        groups = []
        for mesh in meshes:
            triangles = mesh["vertices"][mesh["faces"]]
            triangles = triangles[np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],
                        triangles[:,2]-triangles[:,0]),axis=-1)>1e-10]
            if not len(triangles):
                continue
            material = self.material(override,.1) if override else materials.get(mesh["material_id"])
            if material is None:
                raise ValueError(f"Unknown material parameters for {mesh['material_id']}")
            groups.append((triangles,material))
        self.triangles = np.concatenate([part for part,_ in groups]) if groups else np.empty((0,3,3))
        self.visibility = Visibility(self.triangles)
        self.surface_index = None
        if len(self.triangles)>2048:
            centers = self.triangles.mean(axis=1)
            self.surface_index = cKDTree(centers)
            self.surface_material = np.repeat(np.array([value for _,value in groups]),
                                              [len(part) for part,_ in groups],axis=0)
            self.static = []
        else:
            self.static = [s for part,material in groups for s in planes(part,material)]

    def material(self, name, thickness, scatter=0.):
        p = material_parameters(name,self.carrier,self.catalog)
        return np.array([p["relative_permittivity"],p["conductivity_S_per_m"],thickness,scatter])

    def candidates(self,state,tx,rx,*,exhaustive=False):
        if self.surface_index is not None:
            if exhaustive:
                raise ValueError("Exhaustive reference is restricted to small controlled scenes")
            probes = np.vstack([tx,rx,(tx+rx)*.5])
            _, nearest = self.surface_index.query(probes,k=min(self.limit,len(self.triangles)))
            indices = np.unique(nearest)
            anchor = (tx.mean(0)+rx.mean(0))/2
            ranking = np.argsort(np.linalg.norm(self.triangles[indices].mean(axis=1)-anchor,axis=1))
            static = [planes(self.triangles[i:i+1],self.surface_material[i])[0]
                      for i in indices[ranking[:self.limit]]]
        else:
            static = self.static if exhaustive else self.static[:self.limit]
        actors = [(np.asarray(a["vertices"],float)[a["faces"]],self.material(a["material"],.01))
                  for a in state["actors"]]
        dynamic = [s for part,material in actors for s in planes(part,material)]
        triangles = np.concatenate([part for part,_ in actors]) if actors else np.empty((0,3,3))
        return [*static,*dynamic],triangles

    def visible(self,chain,dynamic,valid=None):
        selected = np.ones(len(chain[0]),dtype=bool) if valid is None else valid.copy()
        for start,end in zip(chain,chain[1:]):
            rows = np.flatnonzero(selected)
            if not len(rows):
                break
            blocked = self.visibility.blocked(start[rows],end[rows])
            for batch in np.array_split(np.flatnonzero(~blocked), max(1,(len(rows)+511)//512)):
                blocked[batch] = segment_hits(start[rows[batch]],end[rows[batch]],dynamic)
            selected[rows[blocked]] = False
        return selected


def path_candidates(surfaces, maximum_order):
    for order in range(1, maximum_order+1):
        for sequence in product(surfaces,repeat=order):
            if all(a is not b for a,b in zip(sequence,sequence[1:])):
                yield sequence
