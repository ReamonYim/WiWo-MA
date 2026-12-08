"""Independent virtual sources with exact polarized endpoint factors."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy.constants import c

from wiwo_ma.neural_sim.geometry import Geometry, segment_hits
from wiwo_ma.neural_sim.wave import field, propagation, rotations, slab, unit
from wiwo_ma.platform.config import frequency_offsets
from .town import ACTOR
from .visibility import backend


@dataclass(frozen=True)
class Patches:
    xyz: np.ndarray
    normals: np.ndarray
    material: np.ndarray
    area: np.ndarray

    @property
    def identity(self):
        return sha256(b"".join(a.tobytes() for a in (self.xyz,self.normals,self.material,self.area))).hexdigest()

    @property
    def bytes(self):
        return sum(a.nbytes for a in (self.xyz,self.normals,self.material,self.area))


def compile_patches(geometry,count,seed,anchor):
    """Area-weighted points on actual triangles, selected once from a fixed ROI."""
    if count<1:
        raise ValueError("Use at least one virtual node")
    triples = geometry.triangles
    if not len(triples):
        return Patches(np.empty((0,3)),np.empty((0,3)),np.empty((0,4)),np.empty(0))
    cross = np.cross(triples[:,1]-triples[:,0],triples[:,2]-triples[:,0])
    area = np.linalg.norm(cross,axis=-1)/2
    centers = triples.mean(axis=1)
    distance = np.linalg.norm(centers-anchor,axis=-1)
    weight = area/(1+(distance/30)**4)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(triples),size=count,p=weight/weight.sum())
    uv = rng.random((count,2))
    uv = np.where(uv.sum(axis=1,keepdims=True)>1,1-uv,uv)
    triangles = triples[indices].astype(float)
    xyz = triangles[:,0]+uv[:,:1]*(triangles[:,1]-triangles[:,0])+uv[:,1:]*(triangles[:,2]-triangles[:,0])
    normals = unit(cross[indices].astype(float))
    if geometry.surface_index is None:
        # Small XML models can contain more than one material. Match exact
        # selected triangle bytes to V1's finite coplanar surfaces offline.
        mapping = {t.astype(np.float32).tobytes():s.material for s in geometry.static for t in s.triangles}
        materials = np.asarray([mapping[t.astype(np.float32).tobytes()] for t in triangles])
    else:
        materials = geometry.surface_material[indices]
    effective_area = np.minimum(area[indices]*weight.sum()/weight[indices]/count,25.)
    return Patches(xyz,normals,materials,effective_area)


class ExactVisibility:
    """Reuse only byte-identical spatial ray batches for a fixed scene."""
    def __init__(self,geometry,vehicle=None,capacity=32):
        self.bvh = backend(geometry.visibility)
        self.vehicle = vehicle
        self.capacity = capacity
        self.cache = OrderedDict()

    def test(self,start,end,actors,profile,*,cache=True,dynamic=True):
        began = perf_counter()
        shape = start.shape[:-1]
        rows = np.c_[start.reshape(-1,3),end.reshape(-1,3)]
        unique,inverse = np.unique(rows,axis=0,return_inverse=True)
        key = sha256(unique.tobytes()).digest()
        cached = self.cache.get(key) if cache else None
        if cached is None:
            blocked = self.bvh.blocked(unique[:,:3],unique[:,3:])
            profile["static_segments"] += len(unique)
            if cache:
                self.cache[key] = blocked.copy()
                self.cache.move_to_end(key)
                if len(self.cache)>self.capacity:
                    self.cache.popitem(last=False)
        else:
            blocked = cached.copy()
            self.cache.move_to_end(key)
            profile["reused_static_segments"] += len(unique)
        profile["static_visibility_s"] += perf_counter()-began
        began = perf_counter()
        if dynamic:
            for actor in actors:
                valid = np.flatnonzero(~blocked)
                profile["dynamic_segments"] += len(valid)
                a,b = unique[valid,:3],unique[valid,3:]
                if self.vehicle is not None and actor["id"]==ACTOR:
                    blocked[valid] = self.vehicle.blocked(a,b,actor)
                else:
                    triangles = np.asarray(actor["vertices"],float)[np.asarray(actor["faces"])]
                    blocked[valid] = segment_hits(a,b,triangles)
        profile["dynamic_visibility_s"] += perf_counter()-began
        return ~blocked[inverse].reshape(shape)


def pad_links(links,rx_map):
    counts = np.bincount(rx_map[:,0])
    width = int(counts.max())
    groups = rx_map[:,0]
    slots = np.arange(len(rx_map))-np.r_[0,np.cumsum(counts[:-1])][groups]
    output = np.zeros((len(counts),width,*links.shape[1:]),dtype=links.dtype)
    output[groups,slots] = links
    valid = np.zeros((len(counts),width),bool)
    valid[groups,slots] = True
    return output,valid


@dataclass
class EndpointFactors:
    tx: np.ndarray
    rx: np.ndarray
    tx_cosine: np.ndarray
    rx_cosine: np.ndarray
    direct: np.ndarray
    rx_map: np.ndarray
    los: np.ndarray
    profile: dict

    def synthesize(self,interaction):
        """Contract three separable angular terms in the same Jones frame."""
        tx,rx = self.tx,self.rx
        result = np.einsum("rpif,pij,tpjf->rtf",rx,interaction[0],tx,optimize=True)
        if len(interaction)==3:
            tx_tilt = tx*self.tx_cosine[...,None,None]
            rx_tilt = rx*self.rx_cosine[...,None,None]
            result += np.einsum("rpif,pij,tpjf->rtf",rx,interaction[1],tx_tilt,optimize=True)
            result += np.einsum("rpif,pij,tpjf->rtf",rx_tilt,interaction[2],tx,optimize=True)
        return self.direct+result

    def design(self,terms=3):
        """Training-only dense design for bounded-size offline complex ridge solves."""
        basis = np.einsum("rpif,tpjf->rtfpij",self.rx,self.tx,optimize=True)
        bases = [basis]
        if terms==3:
            bases.extend([basis*self.tx_cosine[None,:,None,:,None,None],
                          basis*self.rx_cosine[:,None,None,:,None,None]])
        return np.stack(bases,axis=3).reshape(*self.direct.shape,-1)


class WaveField:
    def __init__(self,config,*,nodes=24,seed=117,vehicle=None):
        self.config = config
        began = perf_counter()
        self.geometry = Geometry(config)
        self.geometry_build_s = perf_counter()-began
        anchor = np.mean([np.asarray(b["position_m"]) for b in config["base_stations"]],axis=0)
        started = perf_counter()
        self.patches = compile_patches(self.geometry,nodes,seed,anchor)
        self.compile_s = perf_counter()-started
        self.seed = seed
        self.visibility = ExactVisibility(self.geometry,vehicle)
        self._rx_cache = OrderedDict()
        self._tx_cache = OrderedDict()

    def cached_material_interaction(self):
        patches = self.patches
        fc = self.config["radio"]["carrier_hz"]
        # Two-leg path basis carries two factors of lambda/4pi. This
        # effective-area quadrature yields a dimensionless channel.
        scale = (4*np.pi*fc/c)**2
        strength = patches.area*scale*.05
        matrices = np.zeros((1,len(patches.xyz),2,2),complex)
        matrices[0,:,0,0],matrices[0,:,1,1] = strength,strength
        return matrices

    def prepare(self,state,offsets=None,*,dynamic=True,rotation=True,cache=True,legs=True,material=True):
        begin = perf_counter()
        profile = dict(static_segments=0,dynamic_segments=0,reused_static_segments=0,
                       static_visibility_s=0.,dynamic_visibility_s=0.,tx_wave_s=0.,
                       rx_wave_s=0.,direct_wave_s=0.,endpoint_factor_hits=0)
        cfg,patches = self.config,self.patches
        radio = cfg["radio"]
        carrier = radio["carrier_hz"]
        offsets = frequency_offsets(cfg) if offsets is None else np.asarray(offsets,float)
        if offsets.ndim!=1 or not len(offsets) or not np.isfinite(offsets).all() or np.any(carrier+offsets<=0):
            raise ValueError("Expected a finite grid of baseband offsets with positive absolute frequencies")
        pos = {side:np.asarray(state[side+"_port_positions"],float) for side in ("rx","tx")}
        maps = {side:np.asarray(state[side+"_port_map"],int) for side in ("rx","tx")}
        rmat = {side:rotations(np.asarray(state[side+"_port_orientations_rad"],float))
                for side in ("rx","tx")}
        if not rotation:
            rmat = {side:np.broadcast_to(np.eye(3),value.shape) for side,value in rmat.items()}
        actor_key = b"".join(np.asarray(a["vertices"],float).tobytes() for a in state["actors"]) if dynamic else b""
        tangent = unit(np.cross(patches.normals,np.eye(3)[np.argmin(abs(patches.normals),axis=1)]))
        frame = np.stack((tangent,np.cross(patches.normals,tangent)),axis=-2)

        def leg(side,storage):
            started = perf_counter()
            pos_side,rots,slants = pos[side],rmat[side],maps[side][:,-1]
            key_bytes = b"".join(a.tobytes() for a in (pos_side,rots,slants,offsets))
            key = sha256(key_bytes+actor_key+bytes([material])).digest()
            result = storage.get(key) if cache else None
            if result is not None:
                profile["endpoint_factor_hits"] += 1
                storage.move_to_end(key)
                profile[side+"_wave_s"] += perf_counter()-started
                return result
            ends = np.broadcast_to(patches.xyz,(len(pos_side),*patches.xyz.shape))
            starts = np.broadcast_to(pos_side[:,None,:],ends.shape)
            directions = unit(ends-starts)
            visible = self.visibility.test(starts,ends,state["actors"],profile,cache=cache,dynamic=dynamic)
            math_start = perf_counter()
            vectors = field(radio[side+"_pattern"],radio[side+"_polarization"],slants[:,None],
                            rots[:,None],directions)
            cosine = abs(np.einsum("tpc,pc->tp",directions,patches.normals))
            if side=="tx" and material:
                # Apply the material response in the incident TE/TM frame.
                # The virtual interaction then maps this preconditioned field
                # in the tangent frame to outgoing currents. There is no
                # claim that a fixed point is an exact specular reflector.
                raw_te = np.cross(directions,patches.normals)
                incident_te = unit(np.where(np.linalg.norm(raw_te,axis=-1,keepdims=True)<1e-9,
                                            tangent,raw_te))
                incident_tm = np.cross(directions,incident_te)
                te,tm = slab(cosine,*patches.material[:,:3].T,carrier)
                e_te = np.sum(vectors*incident_te,axis=-1)*te
                e_tm = np.sum(vectors*incident_tm,axis=-1)*tm
                vectors = e_te[...,None]*incident_te-e_tm[...,None]*incident_tm
                vectors *= np.sqrt(np.maximum(0.,1-patches.material[:,3]**2))[None,:,None]
            projection = np.einsum("tpc,pic->tpi",vectors,frame)
            length = np.linalg.norm(ends-starts,axis=-1)
            visible &= length>1e-5
            factor = projection[...,None]*propagation(length,carrier,offsets)[...,None,:]
            result = factor*visible[...,None,None],cosine
            if cache:
                storage[key] = result
                if len(storage)>4:
                    storage.popitem(last=False)
            profile[side+"_wave_s"] += perf_counter()-math_start
            return result

        if legs:
            tx,tx_cos = leg("tx",self._tx_cache)
            rx,rx_cos = leg("rx",self._rx_cache)
        else:
            tx = rx = tx_cos = rx_cos = None
        shape = (len(pos["rx"]),len(pos["tx"]),3)
        t = np.broadcast_to(pos["tx"][None],shape)
        r = np.broadcast_to(pos["rx"][:,None],shape)
        distance = np.linalg.norm(r-t,axis=-1)
        if np.any(distance<1e-6):
            raise ValueError("Coincident ports are outside the propagation model")
        if cfg["rt"]["los"]:
            los = self.visibility.test(t,r,state["actors"],profile,cache=cache,dynamic=dynamic)
            started = perf_counter()
            direction = unit(r-t)
            left = field(radio["tx_pattern"],radio["tx_polarization"],maps["tx"][None,:,-1],rmat["tx"][None],direction)
            right = field(radio["rx_pattern"],radio["rx_polarization"],maps["rx"][:,-1,None],rmat["rx"][:,None],-direction)
            direct = np.sum(left*right,axis=-1)[...,None]*propagation(distance,carrier,offsets)*los[...,None]
            profile["direct_wave_s"] = perf_counter()-started
        else:
            los = np.zeros(shape[:2],bool)
            direct = np.zeros((*shape[:2],len(offsets)),complex)
        profile["prepare_s"] = perf_counter()-begin
        profile["enumerated_reflection_paths"] = 0
        return EndpointFactors(tx,rx,tx_cos,rx_cos,direct,maps["rx"],los,profile)
