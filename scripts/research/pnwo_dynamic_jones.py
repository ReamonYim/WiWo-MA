"""Actor-local complex Jones update for geometry-valid PNWO paths."""

import math

import torch
from torch import nn

C = 299792458.0


class ActorJones(nn.Module):
    """Bounded complex 2x2 interaction correction at moving specular contacts."""

    def __init__(self, width=16):
        super().__init__()
        # Four material inputs, incidence cosine, two Actor-local directions and velocity.
        self.response = nn.Sequential(
            nn.Linear(14, width), nn.Tanh(), nn.Linear(width, 8)
        )
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def interaction_features(self, config, features):
        normal = features[:, 5:8] @ config["rotation"]
        incoming = features[:, 8:11] @ config["rotation"]
        speed = config["velocity_local"].expand(len(features), -1) / 20
        return torch.cat((features[:, :5], normal, incoming, speed), dim=-1)

    def scatter(self, config, cardinal, features, reflection):
        x = self.interaction_features(config, features)
        values = self.response(x.to(self.response[0].weight.dtype))
        weights = torch.tanh(values[:, :8]).to(cardinal.real.dtype).reshape(-1, 2, 2, 2)
        perturbation = torch.view_as_complex(weights.contiguous())
        limit = reflection.abs().amax(-1)[:, None, None] * (0.10 / math.sqrt(8))
        field = (cardinal + limit * perturbation) @ config["incident"][..., None]
        return field, values[:, 8] if values.shape[-1] == 9 else None

    def forward(self, config, cardinal, features, reflection):
        return self.scatter(config, cardinal, features, reflection)[0]


def response_network(width):
    return nn.Sequential(
        nn.Linear(14, width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, 9),
    )


class DynamicJones(ActorJones):
    """Jones residual with a separate confidence output on feasible support."""

    def __init__(self, width):
        nn.Module.__init__(self)
        self.response = response_network(width)
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)


def channel(model, packet, actor=None, *, frequency_tile=16, with_support=False):
    """Reuse the current finite support for a batch of same-Actor legal actions.

    The packet is geometry-only. Native targets and raw identity ledgers do not
    enter this API. Static paths and blocked paths bypass the learned update.
    """
    inverse = packet["inverse"]
    users, ports = map(int, packet["dims"])
    carrier = packet["carrier"].to(torch.float64)
    offsets = packet["offsets"].to(torch.float64)
    result = torch.zeros(
        (users * ports, len(offsets)), dtype=torch.complex128, device=offsets.device
    )
    support = torch.full((users * ports,), -8.0, device=offsets.device)
    if model is not None and actor is not None:
        rotation = torch.as_tensor(
            actor["rotation_matrix"], device=offsets.device, dtype=torch.float64
        )
        speed = (
            torch.as_tensor(
                actor["velocity_m_s"], device=offsets.device, dtype=torch.float64
            )
            @ rotation
        )
        environment = dict(rotation=rotation, velocity_local=speed)
    else:
        environment = None

    for order in range(4):
        prefix = f"o{order}_"
        if prefix + "link" not in packet:
            continue
        link = packet[prefix + "link"]
        length = packet[prefix + "length"]
        if length.dtype != torch.float64:
            raise ValueError(
                "Distances must be formed in Float64 from canonical endpoints"
            )
        if order:
            fields = {
                k: packet[prefix + k]
                for k in (
                    "source",
                    "transport",
                    "reflection",
                    "receiver",
                    "features",
                    "actor_bounces",
                )
            }
            wave = fields["source"].to(torch.complex128)
            reflection = fields["reflection"].to(torch.complex128)
            transport = fields["transport"].to(torch.complex128)
            for j in range(order):
                if j:
                    wave = (transport[:, j - 1] @ wave[..., None])[..., 0]
                propagated = wave * reflection[:, j]
                if environment is not None:
                    indices = fields["actor_bounces"][:, j].nonzero().flatten()
                    diagonal = reflection[indices, j]
                    corrected, logits = model.scatter(
                        dict(environment, incident=wave[indices]),
                        torch.diag_embed(diagonal),
                        fields["features"][indices, j].to(torch.float64),
                        diagonal,
                    )
                    propagated = propagated.index_copy(0, indices, corrected[..., 0])
                    if with_support and logits is not None:
                        support = support.scatter_reduce(
                            0, link[indices], logits, reduce="amax"
                        )
                wave = propagated
            scalar = (fields["receiver"] * wave).sum(-1)
        else:
            scalar = packet[prefix + "direct"].to(torch.complex128)
        amplitude = scalar * C / (4 * torch.pi * carrier * length)
        # Remove integer cycles in float64 before evaluating each exponential.
        carrier_phase = torch.exp(
            -2j * torch.pi * torch.remainder((carrier / C) * length, 1.0)
        )
        amplitude = amplitude * carrier_phase
        for start in range(0, len(offsets), frequency_tile):
            sub = slice(start, start + frequency_tile)
            values = amplitude[:, None] * torch.exp(
                -2j * torch.pi * length[:, None] / C * offsets[sub]
            )
            result[:, sub].index_add_(0, link, values)
    h = result.reshape(users, ports, -1)[:, inverse].permute(1, 0, 2, 3)
    if with_support:
        return h, support.reshape(users, ports)[:, inverse].permute(1, 0, 2)
    return h
