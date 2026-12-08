"""A sparse, measured-boundary neural wave operator for the active Full64 aperture."""

import math

import torch
from torch import nn
import torch.nn.functional as F

C = 299792458.0
CARRIER_HZ = 2.8e9
DESIGNS = {1: (0,), 2: (0, 3), 3: (0, 1, 3)}


def observed_ports(n, device):
    return (
        4 * torch.arange(16, device=device)[:, None]
        + torch.tensor(DESIGNS[n], device=device)[None, :]
    ).flatten()


def shared_control(packet, truth, n):
    """Separate the measured Control port subset from the remaining supervision."""
    idx = observed_ports(n, truth.device)
    return packet, truth[0].index_select(1, idx)


def green(packet):
    phase = -2 * math.pi * packet["delay_s"][..., None] * packet["offsets"].double()
    return packet["carrier_factor"][..., None] * torch.polar(
        torch.ones_like(phase), phase
    ).to(torch.complex64)


def phase_delay(offsets, delays):
    phase = -2 * math.pi * offsets.double()[None, :] * delays.double()[:, None]
    return torch.polar(torch.ones_like(phase), phase).to(torch.complex64)


def aperture_rotations(packet):
    # [arm, port, first two columns] in a duplicated per-user query tensor.
    columns = packet["query"][:, 0, :, 13:19].reshape(-1, 64, 3, 2)
    return columns, torch.linalg.cross(columns[..., 0], columns[..., 1])


def bounded_field(base, update, limit):
    # Limit the learned update per link in RMS; the separately calculated LOS
    # never goes through the learned block.
    base_rms = base.abs().square().mean(-1, keepdim=True).sqrt()
    correction_rms = (
        update.abs().square().mean(-1, keepdim=True).clamp_min(1e-22).sqrt()
    )
    return update * (limit * base_rms / correction_rms).clamp(max=1)


def kernel_field(pos, source, z):
    diff = pos[:, :, :, None, :] - source[None, :, None, :, :]
    src_dist = torch.linalg.vector_norm(source[:, :, None] - source[:, None, :], dim=-1)
    dst_dist = torch.linalg.vector_norm(diff, dim=-1)
    ks = torch.sinc(2 * CARRIER_HZ / C * src_dist)
    cross = torch.sinc(2 * CARRIER_HZ / C * dst_dist)
    gram = ks + 0.025 * torch.eye(
        source.shape[1], device=source.device, dtype=source.dtype
    )
    weights = torch.linalg.solve(gram, cross.transpose(-1, -2)).transpose(-1, -2)
    return torch.einsum("upnf,apqn->aupqf", z, weights.to(z.dtype)), diff


class FourierBlock(nn.Module):
    def __init__(self, features, modes):
        super().__init__()
        self.modes = modes
        self.wr = nn.Parameter(torch.randn(features, features, modes) * 0.04)
        self.wi = nn.Parameter(torch.randn(features, features, modes) * 0.04)
        self.local = nn.Conv1d(features, features, 3, padding=1)
        self.threshold = nn.Parameter(torch.full((features, modes), -6.0))

    def forward(self, x):
        w = torch.complex(self.wr, self.wi)
        m = min(self.modes, x.shape[-1] // 2 + 1)
        s = torch.fft.rfft(x)[..., :m]
        y = torch.einsum("bim,iom->bom", s, w[..., :m])
        shrink = (
            1 - F.softplus(self.threshold[:, :m]) / y.abs().clamp_min(1e-9)
        ).clamp_min(0)
        return F.gelu(self.local(x) + torch.fft.irfft(y * shrink, n=x.shape[-1]))


class ToneUNet(nn.Module):
    """Matched-input Fourier comparator on the regular OFDM lattice."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Conv1d(2, width, 1)
        self.context = nn.Linear(54, width)
        self.detail = FourierBlock(width, 6)
        self.coarse = FourierBlock(width, 5)
        self.head = nn.Conv1d(width, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, base, context):
        lat = self.embed(
            torch.view_as_real(base).reshape(-1, base.shape[-1], 2).transpose(-1, -2)
        )
        lat = self.detail(lat + self.context(context).reshape(-1, lat.shape[1], 1))
        low = self.coarse(F.avg_pool1d(lat, 2))
        y = self.head(
            lat
            + F.interpolate(low, size=lat.shape[-1], mode="linear", align_corners=False)
        )
        return torch.view_as_complex(y.transpose(-1, -2).contiguous()).reshape(
            base.shape
        )


class AngularScattering(nn.Module):
    """Condition complex coefficients of angular/delay modes on known geometry."""

    def __init__(self, width, directions, bins=24):
        super().__init__()
        k = torch.arange(directions, dtype=torch.float64)
        z = 1 - 2 * (k + 0.5) / directions
        polar = (1 - z.square()).sqrt()
        azimuth = math.pi * (3 - math.sqrt(5)) * k
        self.register_buffer(
            "direction",
            torch.stack((polar * azimuth.cos(), polar * azimuth.sin(), z), -1),
        )
        self.register_buffer(
            "delay", torch.linspace(-290e-9, 610e-9, bins, dtype=torch.float64)
        )
        self.scatter = nn.Sequential(
            nn.Linear(81, width), nn.GELU(), nn.Linear(width, 2 * directions)
        )
        nn.init.zeros_(self.scatter[-1].weight)
        nn.init.zeros_(self.scatter[-1].bias)

    def forward(self, packet, idx, z, diff, pol):
        # Query-independent scattering coefficients: only the Control
        # geometry / context and observed field determine these coefficients.
        u, p, n, f = z.shape
        env = torch.cat((packet["env"], packet["scene"]), dim=-1)
        geometry = packet["query"][0].index_select(1, idx)
        context = torch.cat((env[:, None].expand(-1, p * n, -1), geometry), dim=-1)
        gain = self.scatter(context).reshape(u, p, n, len(self.direction), 2)
        gain = torch.view_as_complex(gain.contiguous())

        # The fixed delay pulse basis is an integrated band-limited bin;
        # solve the source density on measured offsets, then evaluate at
        # requested offsets. Carrier-referenced coefficients occur once.
        offsets = packet["offsets"]
        width = self.delay[1] - self.delay[0]
        basis = phase_delay(offsets, self.delay) * torch.sinc(width * offsets).to(
            z.dtype
        )
        gram = basis @ basis.mH + 0.15 * torch.eye(len(self.delay), device=z.device)
        density = z @ torch.linalg.solve(gram, basis).mH

        # The endpoint displacement and orientation act on each complex
        # direction channel inside this layer, before coherent summation.
        lengths = torch.einsum("apqni,ki->apqnk", diff, self.direction)
        phase = (2 * math.pi * CARRIER_HZ / C) * lengths
        modes = torch.polar(torch.ones_like(phase), phase).to(z.dtype)
        target = pol.reshape(len(pol), p, 4, 3).double()
        source = pol[0].index_select(0, idx).reshape(p, n, 3).double()
        dot = torch.einsum("apqi,pni->apqn", target, source)
        qs = torch.einsum("apqi,ki->apqk", target, self.direction)
        ss = torch.einsum("pni,ki->pnk", source, self.direction)
        # Single recorded vertical projection transported with a transverse
        # polarization basis. The missing orthogonal component is unobserved.
        overlap = dot[..., None] - qs[..., None, :] * ss[None, :, None, :, :]
        overlap = overlap / (1 - ss.square()).clamp_min(0.04)[None, :, None]
        modes = modes * overlap.clamp(-3, 3).to(z.dtype)
        transfer = torch.einsum("apqnk,upnk->aupqn", modes, gain) / (
            len(self.direction) * n
        )
        return torch.einsum("aupqn,upnd->aupqd", transfer, density) @ basis


class AnchoredOperator(nn.Module):
    def __init__(self, method="physics", budget=2, width=32, directions=12, limit=0.25):
        super().__init__()
        self.method = method
        self.budget = budget
        self.limit = limit
        if method == "physics":
            self.update = AngularScattering(width, directions)
        elif method == "fourier":
            self.update = ToneUNet(width)
        elif method != "kernel":
            raise ValueError(f"Unknown operator {method}")

    def forward(self, packet, pilots, *, learned=True):
        """Only known geometry and allocated measurements cross this interface."""
        idx = observed_ports(self.budget, pilots.device)
        if pilots.shape != (
            packet["direct"].shape[1],
            len(idx),
            len(packet["offsets"]),
        ):
            raise ValueError("Require only allocated Control pilots")
        reference = green(packet)
        direct = reference * packet["direct"][..., None]
        base = direct[0].index_select(1, idx)
        z = ((pilots - base) / reference[0].index_select(1, idx)).reshape(
            pilots.shape[0], 16, self.budget, pilots.shape[-1]
        )
        pos = packet["tx"].double().reshape(-1, 16, 4, 3)
        src = packet["tx"][0].double().index_select(0, idx).reshape(16, self.budget, 3)
        residual, diff = kernel_field(pos, src, z)
        columns, pol = aperture_rotations(packet)
        if learned and self.method == "physics":
            correction = self.update(packet, idx, z, diff, pol)
            residual = residual + bounded_field(residual, correction, self.limit)
        elif learned and self.method == "fourier":
            scale = z.abs().square().mean((1, 2, 3)).sqrt().clamp_min(1e-6)
            scale = scale[None, :, None, None, None]
            context = torch.cat((packet["env"], packet["scene"]), dim=-1)
            context = context[None, :, None, None].expand(len(pos), -1, 16, 4, -1)
            correction = self.update(residual / scale, context) * scale
            residual = residual + bounded_field(residual, correction, self.limit)
        total = direct + residual.reshape_as(reference) * reference
        loc = packet["tx"].index_select(1, idx)
        rot = columns.index_select(1, idx)
        same = (loc == loc[:1]).all(-1) & (rot == rot[:1]).all((-1, -2))
        measured = torch.where(
            same[:, None, :, None], pilots[None, :, :, :], total.index_select(2, idx)
        )
        return total.index_copy(2, idx, measured)
