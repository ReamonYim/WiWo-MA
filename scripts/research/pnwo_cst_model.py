"""Coordinate and multiscale spectral operators with continuous CFR readout."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Design:
    architecture: str = "hybrid"
    modes: int = 6
    spectral: bool = True
    local: bool = True
    temporal: bool = True
    geometry: bool = True
    threshold: bool = True
    candidate: bool = False
    sobolev: bool = True
    event_mask: bool = True


def shrink(z, gamma):
    magnitude = z.abs()
    return z * ((magnitude - gamma).clamp_min(0) / magnitude.clamp_min(1e-12))


class FourierBlock(nn.Module):
    """FFT only on a regular latent delay grid. Coordinates remain irregular."""

    def __init__(self, width, spec):
        super().__init__()
        self.local = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.modes = spec.modes
        if spec.spectral:
            self.mix = nn.Parameter(torch.randn(self.modes, width, width, 2) * 0.035)
        else:
            self.register_parameter("mix", None)
        if spec.spectral and spec.threshold:
            self.log_threshold = nn.Parameter(torch.full((width,), -5.0))
        else:
            self.register_parameter("log_threshold", None)

    def forward(self, z):
        local = self.local(z)
        if self.mix is None:
            return z + F.gelu(self.norm(local))
        freq = torch.fft.rfft(z, dim=1, norm="ortho")
        length = min(self.modes, freq.shape[1])
        kernel = torch.view_as_complex(self.mix[:length].contiguous())
        mixed = torch.einsum("bmc,mcd->bmd", freq[:, :length], kernel)
        if self.log_threshold is not None:
            mixed = shrink(mixed, F.softplus(self.log_threshold))
        # Pad only the latent delay Fourier spectrum back to its internal grid.
        padded = F.pad(mixed, (0, 0, 0, freq.shape[1] - length))
        y = torch.fft.irfft(padded, n=z.shape[1], dim=1, norm="ortho")
        return z + F.gelu(self.norm(local + y))


def scattering_basis(offsets, bins, max_delay_s=960e-9):
    """Fourier integrals of equal-width piecewise-constant excess-delay cells."""
    width = max_delay_s / bins
    center = (
        torch.arange(bins, device=offsets.device, dtype=offsets.dtype) + 0.5
    ) * width
    return torch.exp(-2j * torch.pi * center[:, None] * offsets) * torch.sinc(
        width * offsets
    )


class ChannelOperator(nn.Module):
    """Continuous branch/trunk field with optional U-shaped latent Fourier mixing."""

    bins = 32
    rank = 8
    width = 18

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        if spec.architecture == "coordinate":
            self.branch = nn.Sequential(
                nn.Linear(62, 144), nn.GELU(), nn.Linear(144, self.rank * self.bins * 2)
            )
        elif spec.architecture == "hybrid":
            self.branch = nn.Sequential(
                nn.Linear(62, 112), nn.GELU(), nn.Linear(112, self.width * self.bins)
            )
            self.fine = FourierBlock(self.width, spec)
            self.coarse = FourierBlock(self.width, spec)
            self.decoder = FourierBlock(self.width, spec)
            self.density = nn.Linear(self.width, self.rank * 2)
        else:
            raise ValueError("Unknown operator architecture")
        self.context = nn.Sequential(nn.Linear(62, 32), nn.GELU())
        self.trunk = nn.Sequential(
            nn.Linear(60, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, self.rank * 2 + 1),
        )
        self.local = (
            nn.Sequential(nn.Linear(28, 48), nn.GELU(), nn.Linear(48, 8))
            if spec.local
            else None
        )

    def environment(self, data):
        env, scene, past = data["env"], data["scene"], data["temporal"]
        if not self.spec.geometry:
            scene = torch.zeros_like(scene)
            env = torch.cat(
                (env[..., :24], torch.zeros_like(env[..., 24:29]), env[..., 29:]),
                dim=-1,
            )
        if not self.spec.temporal:
            past = torch.zeros_like(past)
            env = torch.cat((env[..., :-1], torch.zeros_like(env[..., -1:])), dim=-1)
        x = torch.cat((env, scene, past.expand(len(env), -1)), dim=-1)
        z = self.branch(x)
        if self.spec.architecture == "hybrid":
            shallow = self.fine(z.reshape(len(env), self.bins, self.width))
            down = self.coarse((shallow[:, ::2] + shallow[:, 1::2]) * 0.5)
            deeper = down.repeat_interleave(2, dim=1)
            z = self.density(self.decoder(shallow + deeper)).transpose(1, 2)
            z = z.reshape(len(env), self.rank, 2, self.bins).transpose(-1, -2)
        else:
            z = z.reshape(len(env), self.rank, self.bins, 2)
        density = torch.view_as_complex(z.contiguous()) / self.bins
        return density, self.context(x)

    def interactions(self, data, context):
        points = data["query"]
        if not self.spec.geometry:
            points = torch.cat(
                (points[..., :-2], torch.zeros_like(points[..., -2:])), dim=-1
            )
        candidate = (
            data["candidate"][..., None]
            if self.spec.candidate
            else torch.zeros_like(points[..., :1])
        )
        q = torch.cat((points, candidate), dim=-1)
        c = context[None, :, None].expand(*q.shape[:-1], context.shape[-1])
        values = self.trunk(torch.cat((q, c), dim=-1))
        weights = torch.view_as_complex(
            values[..., :-1].reshape(*q.shape[:-1], self.rank, 2).contiguous()
        )
        high = None
        if self.local is not None:
            high = (
                torch.view_as_complex(
                    self.local(q).reshape(*q.shape[:-1], 4, 2).contiguous()
                )
                * 0.125
            )
        return weights, high, values[..., -1]

    def readout(self, data, density, interactions, offsets):
        weights, high, logit = interactions
        basis = scattering_basis(offsets.to(weights.real.dtype), self.bins)
        by_receiver = density @ basis
        h = torch.einsum("aurk,ukf->aurf", weights, by_receiver)
        if high is not None:
            h = h + high @ basis[::8]
        if self.spec.geometry:
            h = h + data["direct"][..., None]
        # Carrier phase was formed in Float64 at the exact physical endpoints.
        # Continuous query offsets act on the reference flight time only once.
        reference = torch.exp(-2j * torch.pi * data["delay_s"][..., None] * offsets).to(
            h.dtype
        )
        return h * reference * data["carrier_factor"][..., None], logit

    def forward(self, data, offsets):
        density, context = self.environment(data)
        return self.readout(data, density, self.interactions(data, context), offsets)


def direct_channel(data, offsets):
    scalar = data["direct"] * data["carrier_factor"]
    phase = torch.exp(-2j * torch.pi * data["delay_s"][..., None] * offsets).to(
        scalar.dtype
    )
    return scalar[..., None] * phase
