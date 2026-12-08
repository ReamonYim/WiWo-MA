"""Certified finite Actor reflection on exact material-bearing triangles."""

from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from dcn3_mesh import Mesh
from dcn4_city import V3
from dcn_field import C, antenna, dot, reflect


@dataclass
class FiniteHit:
    point: torch.Tensor
    image_valid: torch.Tensor
    inside: torch.Tensor


def solve_finite(tx, rx, triangle, normal, slack=1e-7):
    """Mirror TX through a finite plane and intersect the image-to-RX segment."""
    origin, side1, side2 = triangle.unbind(-2)
    side1, side2 = side1-origin, side2-origin
    dt = dot(tx-origin, normal)
    dr = dot(rx-origin, normal)
    denom = dt + dr
    fraction = dr/torch.where(denom.abs()>1e-12, denom, 1.)
    reflected = tx-2.*dt[..., None]*normal
    point = rx + fraction[..., None]*(reflected-rx)
    p = point-origin
    aa, ab, bb = dot(side1, side1), dot(side1, side2), dot(side2, side2)
    pa, pb = dot(p, side1), dot(p, side2)
    det = aa*bb-ab.square()
    inv = torch.where(det>1e-20, det, 1.).reciprocal()
    u, v = (bb*pa-ab*pb)*inv, (aa*pb-ab*pa)*inv
    image_valid = (dt*dr>0) & (fraction>1e-8) & (fraction<1.-1e-8) & (det>1e-20)
    inside = (u>=-slack) & (v>=-slack) & (u+v<=1.+slack)
    return FiniteHit(point, image_valid, inside)


def rigid(points, center, matrix, local):
    if local:
        return ((points-center)[..., None, :] @ matrix)[..., 0, :]
    return (points[..., None, :] @ matrix.transpose(-2, -1))[..., 0, :] + center


def jones_gain(tx, bounce, rx, normal, law, tx_rotation, rx_rotation, carrier):
    x, y = bounce-tx, rx-bounce
    dx, dy = x.norm(dim=-1).clamp_min(1e-14), y.norm(dim=-1).clamp_min(1e-14)
    inc, out = x/dx[..., None], y/dy[..., None]
    electric = antenna(tx_rotation, inc, True)
    scattered = reflect(electric, inc, out, normal, law, carrier)
    sensor = antenna(rx_rotation, -out, False)
    length = dx+dy
    gain = dot(scattered, sensor)*(C/(4.*np.pi*carrier*length))
    return gain, length, dot(inc, normal).abs()


def spectrum(gain, length, carrier, offsets):
    phase = -2.*np.pi/C * (length[..., None]*carrier + length[..., None]*offsets)
    phase = torch.remainder(phase+np.pi, 2.*np.pi)-np.pi
    return (gain[..., None]*torch.polar(torch.ones_like(phase), phase)).to(torch.complex64)


@triton.jit
def _coherent_spectrum(Gain, Length, Offsets, Out, M:tl.constexpr, N:tl.constexpr,
                       Fc:tl.constexpr, Tile:tl.constexpr):
    """Avoid forming a dense complex frequency tensor for empty Actor links."""
    link = tl.program_id(0)
    ix = tl.arange(0,Tile)
    count = tl.arange(0,N)
    stamp = link*M+ix
    real = tl.load(Gain+2*stamp, ix<M, 0).to(tl.float64)
    imag = tl.load(Gain+2*stamp+1, ix<M, 0).to(tl.float64)
    active = (real!=0.) | (imag!=0.)
    nonzero = tl.sum(active.to(tl.int32),0)>0
    if nonzero:
        delay = tl.load(Length+stamp, active, 0).to(tl.float64)
        offsets = tl.load(Offsets+count).to(tl.float64)
        a = (-2.*3.141592653589793/299792458.) * (delay[None,:]*Fc + delay[None,:]*offsets[:,None])
        a = a+3.141592653589793
        a = a-tl.floor(a/(2.*3.141592653589793))*(2.*3.141592653589793)-3.141592653589793
        cosine, sine = libdevice.cos(a), libdevice.sin(a)
        yr = tl.sum((cosine*real[None,:]-sine*imag[None,:]).to(tl.float32),1)
        yi = tl.sum((cosine*imag[None,:]+sine*real[None,:]).to(tl.float32),1)
    else:
        yr = tl.full((N,),0.,tl.float32)
        yi = tl.full((N,),0.,tl.float32)
    end = (link*N+count)*2
    tl.store(Out+end,yr)
    tl.store(Out+end+1,yi)


def coherent_spectrum(gain, length, carrier, offsets):
    if gain.device.type!="cuda":
        return spectrum(gain, length, carrier, offsets).sum(-2)
    m, n = gain.shape[-1], len(offsets)
    assert m>0 and n==64
    shape = (*gain.shape[:-1], n)
    ret = torch.empty(shape, dtype=torch.complex64, device=gain.device)
    _coherent_spectrum[(gain.numel()//m,)](
        torch.view_as_real(gain.resolve_conj().contiguous()), length.contiguous(), offsets,
        torch.view_as_real(ret), m, n, carrier, triton.next_power_of_2(m),
        num_warps=4, enable_fp_fusion=False)
    return ret


class Reflector:
    def __init__(self, asset, city_asset, device, carrier, offsets):
        with np.load(asset, allow_pickle=False) as data:
            self.triangles, self.normal, self.laws, self.plane, self.admissible = [
                torch.as_tensor(data[x], device=device) for x in ("triangles", "normal", "laws", "plane", "admissible")]
        self.self_mesh = Mesh(V3/"actor-bvh.npz", device)
        self.city = Mesh(city_asset, device)
        self.carrier = carrier
        self.offsets = torch.as_tensor(offsets, device=device, dtype=torch.float64)

    def local_rays(self, x, ids):
        c, r = x["actor_c"][:, None, None, None], x["actor_r"][:, None, None, None]
        tx, rx = x["tx"][:, None, :, None], x["rx"][:, :, None, None]
        t, u = rigid(tx, c, r, True), rigid(rx, c, r, True)
        h = solve_finite(t, u, self.triangles[ids], self.normal[ids])
        return h, t, u, c, r, tx, rx

    def dense(self, x, ids, plane_id, n_plane):
        """Deterministic bounded lookup suitable for CUDA graph replay."""
        hit, a, b, center, rotation, tx, rx = self.local_rays(x, ids)
        z_local = hit.point
        enabled = hit.image_valid & hit.inside & self.admissible[ids] & x["present"][:, None, None, None]
        self1 = self.self_mesh.blocked(a, z_local, enabled)
        self2 = self.self_mesh.blocked(z_local, b, enabled)
        z = rigid(z_local, center, rotation, False)
        clear_local = enabled & ~self1 & ~self2
        city1 = self.city.blocked(tx, z, clear_local)
        city2 = self.city.blocked(z, rx, clear_local)
        accepted = clear_local & ~city1 & ~city2
        # A shared geometric plane/material gives one stationary point even
        # where two mesh faces overlap. Use the first verified member.
        index = torch.arange(len(ids), device=ids.device).expand_as(accepted)
        key = plane_id.expand_as(index)
        first = torch.full((*accepted.shape[:-1], n_plane), len(ids), dtype=index.dtype, device=index.device)
        first.scatter_reduce_(-1, key, torch.where(accepted, index, len(ids)), "amin", include_self=True)
        accepted = accepted & (first.gather(-1, key)==index)
        normals = (self.normal[ids][..., None, :] @ rotation.transpose(-2, -1))[..., 0, :]
        gain, length, cosine = jones_gain(tx, z, rx, normals, self.laws[ids],
                                         x["tx_r"][:, None, :, None], x["rx_r"][:, :, None, None], self.carrier)
        return gain*accepted, length, cosine, accepted

    def exhaustive(self, x, chunk=160):
        """Offline enumeration over all finite faces, regardless of native support."""
        assert len(x["tx"]) == 1
        out = {}
        stats = dict(faces=len(self.triangles), checked_geometry=0, finite_stationary=0,
                     local_self_occluded=0, city_occluded=0, admitted_before_plane_merge=0)
        if not bool(x["present"][0]):
            return out, stats
        seen = set()
        device = x["tx"].device
        for start in range(0, len(self.triangles), chunk):
            ids = torch.arange(start, min(start+chunk, len(self.triangles)), device=device)
            hit, tx_local, rx_local, center, rotation, _, _ = self.local_rays(x, ids)
            stats["checked_geometry"] += int(hit.inside.numel())
            candidates = (hit.inside & hit.image_valid & self.admissible[ids]).nonzero()
            stats["finite_stationary"] += len(candidates)
            if not len(candidates):
                continue
            _, u, t, j = candidates.T
            a, b, p = tx_local[0, 0, t, 0], rx_local[0, u, 0, 0], hit.point[0, u, t, j]
            m = torch.ones(len(p), dtype=torch.bool, device=device)
            local = self.self_mesh.blocked(a, p, m) | self.self_mesh.blocked(p, b, m)
            stats["local_self_occluded"] += int(local.sum())
            point = rigid(p, center[0, 0, 0, 0], rotation[0, 0, 0, 0], False)
            tx, rx = x["tx"][0, t], x["rx"][0, u]
            blocked = self.city.blocked(tx, point, ~local) | self.city.blocked(point, rx, ~local)
            stats["city_occluded"] += int((~local & blocked).sum())
            ok = ~local & ~blocked
            stats["admitted_before_plane_merge"] += int(ok.sum())
            if not bool(ok.any()):
                continue
            u, t, face = u[ok], t[ok], ids[j[ok]]
            tx, rx, point = tx[ok], rx[ok], point[ok]
            orient = rotation[0, 0, 0, 0]
            g, length, cos = jones_gain(tx, point, rx, (self.normal[face] @ orient.T), self.laws[face],
                                        x["tx_r"][0, t], x["rx_r"][0, u], self.carrier)
            waves = spectrum(g, length, self.carrier, self.offsets).cpu().numpy()
            decoded = torch.stack((u, t, face, self.plane[face]), -1).cpu().tolist()
            for (user, port, triangle, plane), xyz, l, wave, angle in zip(
                    decoded, point.cpu().numpy(), length.cpu().tolist(), waves, cos.cpu().tolist(), strict=True):
                key = (user, port, plane)
                if key in seen:
                    continue
                out[key] = (triangle, xyz, l, wave, angle)
                seen.add(key)
        return out, stats
