"""Query a receiver-coordinate-indexed static field and a bounded Actor dictionary."""

import numpy as np
import torch
from torch import nn

from dcn2_fit import load_atlas
from dcn3_fit import read_checkpoint
from dcn4_actor import Reflector, coherent_spectrum, rigid, spectrum
from dcn4_city import V3, read
from dcn4_dictionary import subset
from dcn_field import C, antenna, dot, reflect


def coordinate_binding(receivers, anchors):
    return ((receivers[..., None, :]-anchors).square().sum(-1)).argmin(-1)


class StaticField:
    def __init__(self, site, device, frequencies, vehicle, city):
        ds = V3/"dataset"
        meta = read(ds/"manifest.json")
        _, ck = read_checkpoint(V3/"model-mesh", ds, device)
        atlas = load_atlas(ds, meta, site, 22, frequencies, device)
        prior = ck["calibration"][site]
        self.anchor = prior["reference"]["rx"][0]
        self.base = prior["center"]*(atlas.kind==0)
        self.active = atlas.active
        self.normal, self.offset, self.law = atlas.normal, atlas.offset, atlas.material
        self.support = atlas.occupied & (atlas.kind==0)
        self.fc, self.freq = atlas.carrier, atlas.offsets
        self.vehicle, self.city = vehicle, city

    def readout(self, state, exact_static=False, use_id=False):
        idx = torch.arange(len(self.anchor), device=self.anchor.device) if use_id else coordinate_binding(state["rx"], self.anchor)
        n, d, laws, active, c, support = [
            x[idx] for x in (self.normal, self.offset, self.law, self.active, self.base, self.support)]
        images = [state["tx"][:, None, :, None, :]]
        rx = state["rx"][:, :, None, None, :]
        for j in range(3):
            normal = n[..., j, :]
            xx = images[-1]-2.*(dot(images[-1], normal)-d[..., j])[..., None]*normal
            images.append(torch.where(active[..., j, None], xx, images[-1]))
        ray = rx-images[-1]
        total = ray.norm(dim=-1).clamp_min(1e-14)
        last = ray/total[..., None]
        directions = [last]
        for j in range(2, -1, -1):
            normal, out = n[..., j, :], directions[-1]
            d_in = out-2.*dot(out, normal)[..., None]*normal
            directions.append(torch.where(active[..., j, None], d_in, out))
        directions.reverse()
        electric = antenna(state["tx_r"][:, None, :, None], directions[0], True)
        for j in range(3):
            e = reflect(electric, directions[j], directions[j+1], n[..., j, :], laws[..., j, :], self.fc)
            electric = torch.where(active[..., j, None], e, electric)
        signal = dot(electric, antenna(state["rx_r"][:, :, None, None], -last, False))*C/(4.*np.pi*self.fc*total)
        # Trace known paths backwards. This only queries visibility on the
        # resident triangle indexes and never searches for a city path.
        end = rx
        present = state["present"][:, None, None, None]
        center, matrix = state["actor_c"][:, None, None, None], state["actor_r"][:, None, None, None]

        def local(p):
            return rigid(p, center, matrix, True)

        visible = support & (abs(c)>0)
        for j in range(2, -1, -1):
            normal = n[..., j, :]
            to_image = images[j+1]-end
            denom = dot(to_image, normal)
            t = (d[..., j]-dot(end, normal))/torch.where(abs(denom)>1e-10, denom, 1.)
            point = end + t[..., None]*to_image
            stage = active[..., j] & visible
            available = ~self.vehicle.blocked(local(end), local(point), stage & present)
            if exact_static:
                step = normal*.00012
                available = (available & (t > 1e-8) & (t < 1.-1e-8)
                             & self.city.blocked(point-step, point+step, stage)
                             & ~self.city.blocked(point, end, stage))
            visible = visible & (~active[..., j] | available)
            end = torch.where(active[..., j, None], point, end)
        start = images[0]
        visible = visible & ~self.vehicle.blocked(local(start), local(end), visible & present)
        if exact_static:
            # Permit newly visible LOS at a moved endpoint even if the nearest
            # calibration anchor had no corresponding LOS coefficient.
            direct = support[..., :1]
            los_valid = ~(self.city.blocked(start, rx, direct) |
                          self.vehicle.blocked(local(start), local(rx), direct & present))
            visible = visible & ~self.city.blocked(start, end, visible)
            first_slot = torch.arange(c.shape[-1], device=c.device)==0
            visible = torch.where(first_slot, support & los_valid, visible)
            c = torch.where(first_slot, torch.ones_like(c), c)
        basis = spectrum(signal * visible * c, total, self.fc, self.freq)
        return basis[..., 0, :], basis[..., 1:, :].sum(-2)


def interpolate(receivers, anchor, values, radius=.055):
    """Blend complex, phase-demodulated field ratios in physical RX space."""
    delta = receivers[..., None, :]-anchor
    distance = delta.square().sum(-1)
    # Compact weighting keeps calibration local rather than pulling a nearby
    # dormant UE ID's complex coefficients across a spatial boundary.
    top, idx = distance.topk(min(4, len(anchor)), largest=False)
    weight = (1.-top/radius**2).clamp_min(0.).square()/(top+(.004**2))
    observed = values[idx]
    total = weight.sum(-1)
    confidence = (1.-top[..., 0]/radius**2).clamp_min(0.)
    blend = (weight[..., None] * observed).sum(-2)/total.clamp_min(1e-12)[..., None]
    return (1.+confidence[..., None]*(blend-1.)*total.gt(0)[..., None]).to(values.dtype)


class ActorGain(nn.Module):
    """A bounded material/passive correction on admitted geometric rays only."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, gain, distance, cosine, material):
        scale = material[..., 0].clamp(1., 1e5).log()/12
        features = torch.stack((cosine, distance.clamp_max(250.)/250, (gain.abs()*1e3).clamp_max(2.),
                                scale.expand_as(cosine)), dim=-1).float()
        adjustment = torch.view_as_complex(self.mlp(features).tanh().contiguous())
        return gain*(1.+.30*adjustment)


class Field:
    def __init__(self, out, site, device, static, *, variant="expanded", budget=32, trained=None):
        meta = read(V3/"dataset/manifest.json")
        radio = meta["radio"]
        f = (np.arange(radio["num_subcarriers"])-(radio["num_subcarriers"]-1)/2)*radio["subcarrier_spacing_hz"]
        self.reflector = Reflector(out/"actor-faces.npz", out/"static-bvh.npz", device, radio["carrier_hz"], f)
        self.variants = subset(read(out/"actor-dictionary.json"), variant, site, budget, self.reflector, device)
        self.static = StaticField(site, device, f, self.reflector.self_mesh, self.reflector.city)
        self.scales = None
        self.gains = trained
        self.exact_static = static

    def actor_operands(self, state):
        k, plane, count = self.variants
        return self.reflector.dense(state, k, plane, count)

    def actor(self, state, fused=False):
        if len(self.variants[0]) == 0:
            x = state["tx"]
            return torch.zeros((len(x), 40, 64, 64), device=x.device, dtype=torch.complex64)
        g, length, cosine, _ = self.actor_operands(state)
        if self.gains is not None:
            g = self.gains(g, length, cosine, self.reflector.laws[self.variants[0]])
        if fused:
            return coherent_spectrum(g, length, self.reflector.carrier, self.reflector.offsets)
        return spectrum(g, length, self.reflector.carrier, self.reflector.offsets).sum(-2)

    def __call__(self, state, fused=False):
        los, refl = self.static.readout(state, exact_static=self.exact_static)
        if self.scales is not None:
            coord, values = self.scales
            refl = refl * interpolate(state["rx"], coord, values)[..., None]
        actor = self.actor(state, fused=fused)
        return los+refl+actor, actor
