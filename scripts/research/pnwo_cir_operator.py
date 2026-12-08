"""Continuous ray-backed and local scattering operators for measured V/V CIR."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from pnwo_anchor_model import green, ToneUNet

C = 299792458.0
FC = 2.8e9
BUDGETS = {1: (0,), 2: (0, 3), 4: (0, 1, 2, 3)}
FEATURES = (
    "tx",
    "rx",
    "offsets",
    "env",
    "scene",
    "query",
    "direct",
    "carrier_factor",
    "delay_s",
    "ray_tx",
    "ray_rx",
    "ray_coef",
    "ray_delay",
    "ray_vertex",
    "ray_kind",
    "measured",
    "actor_pos",
    "actor_rot",
    "actor_size",
    "budget",
)


def unit(x):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-12)


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def polar(phase):
    return torch.polar(torch.ones_like(phase), phase).to(torch.complex64)


def orientation(columns):
    cols = columns.reshape(*columns.shape[:-1], 3, 2).double()
    return torch.cat(
        (cols, torch.linalg.cross(cols[..., 0], cols[..., 1])[..., None]), dim=-1
    )


def vertical(rot, direction):
    local = (rot.mT @ direction[..., None])[..., 0]
    theta = local[..., 2].clamp(-1, 1).acos()
    phi = torch.atan2(local[..., 1], local[..., 0])
    vec = torch.stack(
        (theta.cos() * phi.cos(), theta.cos() * phi.sin(), -theta.sin()), -1
    )
    alpha = math.radians(65)
    loss = (
        12 * ((theta - math.pi / 2) / alpha).square() + 12 * (phi / alpha).square()
    ).clamp_max(30)
    return (rot @ vec[..., None])[..., 0] * 10 ** ((8 - loss[..., None]) / 20)


def physical_wave(coefficient, delay, delta, polarization, weight, offsets):
    """Carrier is present in the measured coefficient, so propagate only its change."""
    scale = (C * delay) / (C * delay + delta).clamp_min(0.01)
    ph = (
        -2
        * math.pi
        * (
            (FC * delta / C).remainder(1.0)[..., None]
            + (delay + delta / C)[..., None] * offsets
        )
    )
    return (coefficient * scale * polarization * weight).to(torch.complex64)[
        ..., None
    ] * polar(ph)


def lock(packet, field):
    n = int(packet["budget"])
    idx = (
        torch.arange(16, device=field.device)[:, None] * 4
        + torch.tensor(BUDGETS[n], device=field.device)
    ).flatten()
    tx = packet["tx"][:, idx]
    rot = packet["query"][:, 0, idx, 13:19]
    stationary = (tx == tx[:1]).all(-1) & (rot == rot[:1]).all(-1)
    observed = packet["measured"][None]
    return field.index_copy(
        2, idx, torch.where(stationary[:, None, :, None], observed, field[:, :, idx])
    )


def green_actor(d, transmit, receive, coefficient):
    # An effective point scatterer. This is a two-leg Green product with an
    # unknown scattering cross-section, not a slab or specular mirror model.
    q = d["actor_pos"] + d["actor_rot"][:, 2] * d["actor_size"][2] * 0.38
    first = q - d["tx"]
    last = q - d["rx"]
    de = norm(first)
    dr = norm(last)
    e1 = vertical(transmit, unit(first))
    e2 = vertical(receive, unit(last))
    normal = d["actor_rot"][:, 2]
    # Tangential field in the local Actor surface frame.
    e1 = e1 - (e1 * normal).sum(-1, keepdim=True) * normal
    e2 = e2 - (e2 * normal).sum(-1, keepdim=True) * normal
    pol = torch.einsum("atd,ud->aut", e1, e2)
    length = de[:, None, :] + dr[None, :, None]
    spread = (C / (4 * math.pi * FC)) ** 2 / (
        de[:, None, :] * dr[None, :, None]
    ).clamp_min(0.04)
    phase = (
        -2
        * math.pi
        * (
            (FC * length / C).remainder(1.0)[..., None]
            + length[..., None] / C * d["offsets"]
        )
    )
    return (coefficient * pol * spread).to(torch.complex64)[..., None] * polar(phase)


def rays(d, txrot, net=None, linear=False):
    tx, rx = d["ray_tx"], d["ray_rx"]
    m = d["tx"].shape[0]
    f = len(d["offsets"])
    n = int(d["budget"])
    local = torch.tensor(BUDGETS[n], device=tx.device)
    apertures = d["tx"].reshape(m, 16, 4, 3)
    anchors = apertures[0].index_select(1, local)
    raw = (
        norm(apertures[:, :, :, None] - anchors[None, :, None, :])
        .clamp_min(2e-5)
        .reciprocal()
        .square()
    )
    weights = raw / raw.sum(-1, keepdim=True)
    target = 4 * (tx // 4)[:, None] + torch.arange(4, device=tx.device)
    txslot = torch.searchsorted(local, (tx % 4).contiguous())
    source = d["tx"][0, tx]
    dest = d["tx"][:, target]
    displacement = dest - source[None, :, None, :]
    first = d["ray_vertex"] - source
    direction = unit(first)
    destination = d["ray_vertex"][None, :, None] - dest
    parent = (d["ray_kind"] > 1).long()
    gate = 1.0
    if net is not None:
        # The density network controls where the first interaction moves
        # and how its support changes with a continuous endpoint displacement.
        context = torch.cat(
            (
                d["env"][rx, :18],
                d["scene"][rx, :10],
                direction.float(),
                (norm(first) / 100).float()[:, None],
                d["ray_kind"][:, None].float() / 3,
            ),
            dim=-1,
        )
        modal = net(context).tanh().double()
        # Shift the first vertex tangent to its incident direction, as a
        # learned local scattering response, proportional to the movement.
        slope = (
            modal[:, :3] - (modal[:, :3] * direction).sum(-1, keepdim=True) * direction
        )
        travel = norm(displacement)
        destination = destination + 0.75 * travel[..., None] * slope[None, :, None]
        gate = 1 + 0.7 * modal[None, :, None, 3] * (travel / 0.04).clamp_max(1)
    delta = (
        -(displacement * direction[None, :, None]).sum(-1)
        if linear
        else norm(destination) - norm(first)[None, :, None]
    )
    projected = vertical(txrot[0, tx], direction)
    electric = vertical(
        txrot[:, target], unit(destination) if not linear else direction[None, :, None]
    )
    pol = (projected[None, :, None] * electric).sum(-1) / projected.square().sum(
        -1
    ).clamp_min(1e-7)[None, :, None]
    mix = (
        weights[:, tx // 4]
        .gather(-1, txslot[None, :, None, None].expand(m, -1, 4, 1))
        .squeeze(-1)
        * gate
    )
    field = physical_wave(
        d["ray_coef"][None, :, None],
        d["ray_delay"][None, :, None],
        delta,
        pol,
        mix,
        d["offsets"],
    )
    index = ((parent * 40 + rx) * 64)[:, None] + target
    out = torch.zeros((m, 2 * 40 * 64, f), dtype=field.dtype, device=tx.device)
    out.index_add_(1, index.flatten(), field.reshape(m, -1, f))
    return out.reshape(m, 2, 40, 64, f)


class Operator(nn.Module):
    def __init__(self, method, width=32):
        super().__init__()
        self.method = method
        if method == "wave":
            self.density = nn.Sequential(
                nn.Linear(33, width), nn.SiLU(), nn.Linear(width, 4)
            )
            self.patch = nn.Sequential(
                nn.Linear(15, width), nn.SiLU(), nn.Linear(width, 3)
            )
            for net in (self.density, self.patch):
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
        if method == "fourier":
            self.net = ToneUNet(8)

    def forward(self, d, modal=None, *, freeze_matching=True):
        tx = orientation(d["query"][:, 0, :, 13:19])
        direct = green(d) * d["direct"][..., None]
        parts = rays(
            d,
            tx,
            self.density if self.method == "wave" else None,
            linear=self.method == "tangent",
        )
        residual = parts.sum(1)
        actor = parts[:, 1]
        if self.method == "wave":
            cur = d["tx"][:, None]
            control = d["tx"][:1, None]
            q = d["query"][..., :13]
            x = torch.cat(
                (
                    q,
                    (norm(cur - control) * 100)[..., None]
                    .expand(-1, 40, -1, -1)
                    .float(),
                    d["query"][..., -1:],
                ),
                -1,
            )
            base = self.patch(x).tanh()
            gate = base[..., 2].sigmoid()
            rotation = orientation(d["query"][0, :, 0, 19:25])
            # Phase reference to known local patch. A complex coefficient
            # can introduce a component absent from any measured ray.
            innovation = green_actor(
                d, tx, rotation, torch.complex(base[..., 0], base[..., 1]) * gate * 0.12
            )
            actor = actor + innovation
            residual = residual + innovation
        elif self.method == "fourier":
            env = torch.cat((d["env"], d["scene"]), -1)
            context = env[None, :, None].expand(len(tx), -1, 64, -1)
            scale = residual.square().abs().mean().sqrt().clamp_min(1e-6)
            residual = residual + scale * self.net(residual / scale, context)
        elif self.method == "rank" and modal is not None:
            # Same continuous CIR input, followed by a train-only rank-2
            # projection on each panel after Green phase de-embedding.
            reference = green(d)
            reduced = (residual / reference).reshape(len(tx), 40, 16, 4, -1)
            residual = (
                torch.einsum("aupif,pij->aupjf", reduced, modal).reshape_as(reference)
                * reference
            )
        return (
            lock(d, direct + residual) if freeze_matching else direct + residual
        ), actor


def objective(pred, actor, target, support):
    def relative(x, y, ref):
        cap = ref.abs().square().sum() * 1e-7 + 1e-24
        return (x - y).abs().square().sum() / y.abs().square().sum().clamp_min(cap)

    absolute = relative(pred, target, target)
    dp = pred[1:] - pred[:1]
    dt = target[1:] - target[:1]
    delta = relative(dp, dt, target)
    evidence = (actor.abs().square().mean(-1).clamp_min(1e-18).sqrt() / 1e-6).log()
    event = F.binary_cross_entropy_with_logits(
        evidence, support.float(), pos_weight=torch.tensor(3.0, device=pred.device)
    )
    return absolute + 0.35 * delta + 0.003 * event
