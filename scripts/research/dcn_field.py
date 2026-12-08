"""Offline image modes and learned continuous coefficients for Full64 queries.

The resident atlas contains surface planes and their material laws, never query
labels. Runtime rounds no coordinates, traces no rays and reads no path table.
"""

import math

import torch
from torch import nn

C = 299792458.
E0 = 8.8541878188e-12
POSE = ("tx", "rx", "tx_r", "rx_r", "actor_c", "actor_r", "half", "present")


def dot(a, b):
    return (a * b).sum(-1)


def unit(x):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-14)


def cross(a, b):
    return torch.linalg.cross(a, b, dim=-1)


def antenna(r, direction, directional):
    local = torch.matmul(r.transpose(-1, -2), direction[..., None])[..., 0]
    theta = local[..., 2].clamp(-1., 1.).acos()
    phi = torch.atan2(local[..., 1], local[..., 0])
    basis = torch.stack((theta.cos() * phi.cos(), theta.cos() * phi.sin(), -theta.sin()), -1)
    out = torch.matmul(r, basis[..., None])[..., 0]
    if directional:
        width = math.radians(65.)
        attenuation = ((12 * ((theta - math.pi / 2) / width).square()).clamp_max(30.)
                       + (12 * (phi / width).square()).clamp_max(30.)).clamp_max(30.)
        out = out * torch.pow(10., (8. - attenuation) / 20.)[..., None]
    return out


def reflect(e, incoming, outgoing, n, law, fc):
    normal_cross = cross(incoming, n)
    eye = torch.eye(3, device=e.device, dtype=incoming.dtype)
    alternative = cross(incoming, eye[incoming.abs().argmin(-1)])
    s = unit(torch.where((normal_cross.square().sum(-1) < 1e-18)[..., None], alternative, normal_cross))
    ti, to = cross(incoming, s), cross(outgoing, s)
    ci = dot(incoming, n).abs().clamp(1e-9, 1.)
    eta = law[..., 0] - 1j * law[..., 1] / (2 * math.pi * fc * E0)
    q = (eta - (1. - ci.square())).sqrt()
    x = (-4j * math.pi * (fc / C) * law[..., 2] * q).exp()
    rs, rp = (ci - q) / (ci + q), (eta * ci - q) / (eta * ci + q)
    rs, rp = rs * (1. - x) / (1. - rs.square() * x), rp * (1. - x) / (1. - rp.square() * x)
    return (dot(e, s)[..., None] * rs[..., None] * s
            + dot(e, ti)[..., None] * rp[..., None] * to) * (1. - law[..., 3].square()).clamp_min(0.).sqrt()[..., None]


def box_blocked(a, b, state):
    """Segment against the rigid Actor envelope. Conservative mesh surrogate."""
    expand = (slice(None),) + (None,) * (a.ndim - 2)
    center = state["actor_c"][expand]
    rotation = state["actor_r"][expand]
    half = state["half"][expand]
    x = ((a - center)[..., None, :] @ rotation)[..., 0, :]
    y = ((b - center)[..., None, :] @ rotation)[..., 0, :]
    displacement = y - x
    parallel = displacement.abs() < 1e-10
    reciprocal = torch.where(parallel, torch.ones_like(displacement), displacement).reciprocal()
    t0, t1 = (-half - x) * reciprocal, (half - x) * reciprocal
    low = torch.where(parallel, -torch.inf, torch.minimum(t0, t1)).amax(-1)
    high = torch.where(parallel, torch.inf, torch.maximum(t0, t1)).amin(-1)
    outside = (parallel & (x.abs() >= half)).any(-1)
    return (state["present"][expand] & ~outside & (low < 1.) & (high > 0.)
            & (high > low))


class Atlas(nn.Module):
    def __init__(self, arrays, carrier, offsets):
        super().__init__()
        for name, value in arrays.items():
            self.register_buffer(name, torch.as_tensor(value).repeat_interleave(4, dim=1))
        self.carrier = carrier
        self.register_buffer("offsets", torch.as_tensor(offsets, dtype=torch.float64))

    def operands(self, state, *, interaction=True):
        tx = state["tx"][:, None, :, None, :]
        rx = state["rx"][:, :, None, None, :]
        # Plane (n,d) is world-fixed for buildings and rigidly transformed for Actors.
        a_r = state["actor_r"][:, None, None, None, None]
        n = torch.where(self.moving[None, ..., None], (a_r @ self.normal[None, ..., None])[..., 0], self.normal)
        d = self.offset + torch.where(self.moving, dot(n, state["actor_c"][:, None, None, None, None]), 0.)
        order_active = self.active[None]
        images = [tx]
        for i in range(3):
            normal, offset = n[..., i, :], d[..., i]
            reflected = images[-1] - 2. * (dot(images[-1], normal) - offset)[..., None] * normal
            images.append(torch.where(order_active[..., i, None], reflected, images[-1]))
        last_direction = rx - images[-1]
        length = torch.linalg.vector_norm(last_direction, dim=-1).clamp_min(1e-9)
        last_direction = last_direction / length[..., None]
        directions = [last_direction]
        for i in range(2, -1, -1):
            normal = n[..., i, :]
            incoming = directions[-1] - 2. * dot(directions[-1], normal)[..., None] * normal
            directions.append(torch.where(order_active[..., i, None], incoming, directions[-1]))
        directions.reverse()
        e = antenna(state["tx_r"][:, None, :, None], directions[0], True)
        for i in range(3):
            switched = reflect(e, directions[i], directions[i+1], n[..., i, :], self.material[None, ..., i, :], self.carrier)
            e = torch.where(order_active[..., i, None], switched, e)
        r = antenna(state["rx_r"][:, :, None, None], -last_direction, False)
        gain = dot(e, r) * (C / (4. * math.pi * self.carrier * length))
        valid = self.occupied & (~self.moving.any(-1) | state["present"][:, None, None, None])
        blocked = torch.zeros_like(length, dtype=torch.bool)
        if interaction:
            end = rx
            for i in range(2, -1, -1):
                vector = images[i+1] - end
                n_i = n[..., i, :]
                denom = dot(vector, n_i)
                t = (d[..., i] - dot(end, n_i)) / torch.where(
                    denom.abs() < 1e-11, torch.ones_like(denom), denom)
                point = end + t[..., None] * vector
                active = order_active[..., i]
                blocked |= active & box_blocked(end, point, state)
                end = torch.where(active[..., None], point, end)
            blocked |= box_blocked(tx, end, state)
            # The Actor envelope cannot establish self-visibility of its own
            # reflecting surface. Only apply it to wholly static modes.
            valid = valid & ~(blocked & (self.kind == 0))
        return gain * valid, length, blocked

    def phase(self, length, offsets=None, reference_length=None):
        if offsets is None:
            offsets = self.offsets
        carrier_length = length if reference_length is None else reference_length
        angle = -2. * math.pi / C * (carrier_length[..., None] * self.carrier + length[..., None] * offsets)
        angle = torch.remainder(angle + math.pi, 2. * math.pi) - math.pi
        return torch.polar(torch.ones_like(angle), angle)

    def kernel(self, state, interaction=True, reference_length=None):
        gain, length, blocked = self.operands(state, interaction=interaction)
        return gain[..., None] * self.phase(length, reference_length=reference_length), gain, length, blocked


def features(state, reference, blocked=None, multiscale=True, has_actor=True):
    tx = state["tx"][:, None, :, :]
    rx = state["rx"][:, :, None, :]
    tx_delta = (tx - reference["tx"][:, None, :, :]).expand(-1, 40, -1, -1)
    rx_delta = (rx - reference["rx"][:, :, None, :]).expand(-1, -1, 64, -1)
    tx_x = state["tx_r"][:, None, :, :, 0].expand(-1, 40, -1, -1)
    tx_z = state["tx_r"][:, None, :, :, 2].expand(-1, 40, -1, -1)
    rx_x = state["rx_r"][:, :, None, :, 0].expand(-1, -1, 64, -1)
    ray = unit(rx - tx)
    offsets = torch.cat((tx_delta, rx_delta), -1)
    data = [tx_delta * 20., rx_delta * 20., tx_x, tx_z, rx_x, ray, (rx - tx) / 160.]
    if multiscale:
        for wavelength in (.025, .10, .40):
            data.extend(((offsets * (2 * math.pi / wavelength)).sin(),
                         (offsets * (2 * math.pi / wavelength)).cos()))
    if has_actor:
        center = state["actor_c"][:, None, None, :]
        rotation = state["actor_r"][:, None, None, :, :]
        local = ((tx - center)[..., None, :] @ rotation)[..., 0, :] / 120.
        local_r = ((rx - center)[..., None, :] @ rotation)[..., 0, :] / 120.
        if blocked is None:
            blocked = box_blocked(tx, rx, state)[..., None]
        data.extend((local.expand(-1, 40, -1, -1), local_r.expand(-1, -1, 64, -1),
                     blocked.to(tx.dtype), state["present"][:, None, None, None].expand(-1, 40, 64, -1)))
    return torch.cat(data, -1).float()


class SceneField(nn.Module):
    def __init__(self, width, input_size, outputs, direct=False):
        super().__init__()
        self.direct = direct
        self.scene = nn.Parameter(torch.zeros(40, 16, 8))
        self.net = nn.Sequential(nn.Linear(input_size + 8, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, 2 * outputs))
        if not direct:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        scene = self.scene.repeat_interleave(4, dim=1).expand(x.shape[0], -1, -1, -1)
        values = self.net(torch.cat((x, scene), -1))
        return torch.view_as_complex(values.reshape(*values.shape[:-1], -1, 2).contiguous())


def compose(kernel, coefficients):
    return (kernel * coefficients[..., None]).sum(-2).to(torch.complex64)
