"""Match independently resolved modes by location, interaction, material and direction."""

from collections import Counter, defaultdict

import numpy as np

from nwt_native_support import ACTOR_PREFIX
from pnwo_high_order_compression import C, Transfer
from pnwo_reference import attribution_metrics


NAMES = (
    "unmatched_native",
    "native_failed_finite_or_visibility",
    "additional_finite_geometry",
    "matched_amplitude",
    "matched_phase",
    "extra_native_coherent_records",
    "actor_static_or_actor_only",
)


def multipath_field(coefficient, delay, frequency):
    return coefficient * np.exp(-2j * np.pi * delay * frequency)


def field_breakdown(terms, target, actual_error):
    norm = max(float(np.vdot(target, target).real), 1e-30)
    cross = {
        f"{a} × {b}": 2 * float(np.vdot(terms[a], terms[b]).real) / norm
        for i, a in enumerate(NAMES)
        for b in NAMES[i + 1 :]
    }
    return dict(
        **attribution_metrics(terms, actual_error, target),
        signed_pairwise_interference=cross,
    )


def compare_geometry(packet, action, native, records, solved):
    offsets = packet["offsets"]
    mapping = packet["inverse"][action]
    nt = int(packet["dims"][1])
    reverse = {int(i): tx for tx, i in enumerate(mapping)}
    terms = {name: np.zeros_like(native, dtype=complex) for name in NAMES}
    geometry = np.zeros_like(native, dtype=complex)
    archived = np.zeros_like(native, dtype=complex)
    counted = Counter()
    for order in range(4):
        prefix = f"o{order}_"
        model = Transfer(packet, (order,))
        modes = defaultdict(list)
        field = np.empty((0, len(offsets)), complex)
        current = np.empty(0, bool)
        if model.split:
            links, length, coefficient = model.split[0]
            field = coefficient[:, None] * np.exp(
                -2j * np.pi * length[:, None] / C * offsets[None]
            )
            current = np.array([int(k % nt) in reverse for k in links], bool)
            for i in np.flatnonzero(current):
                k = int(links[i])
                modes[k // nt, 0, reverse[k % nt]].append(i)
                geometry[k // nt, 0, reverse[k % nt]] += field[i]
        taken = np.zeros(len(field), bool)
        for (link, identities), branch in records.items():
            if len(identities) != order:
                continue
            true = np.stack(
                [multipath_field(row[2], row[1], offsets) for row in branch]
            )
            archived[link] += true.sum(0)
            actor = [name.startswith(ACTOR_PREFIX) for name, _, _ in identities]
            candidate = np.array(modes[link], dtype=int)
            if order and len(candidate):
                p = packet[prefix + "vertices"][candidate]
                distance = np.linalg.norm(p - branch[0][0], axis=-1).max(1)
                supported_actor = (
                    packet[prefix + "actor_bounces"][candidate] == actor
                ).all(1)
                candidate = candidate[(distance <= 0.002) & supported_actor]
            proof = solved.get((link, identities))
            if proof is None:
                terms[
                    "actor_static_or_actor_only"
                    if any(actor)
                    else "native_failed_finite_or_visibility"
                ][link] -= true.sum(0)
                counted[f"order{order}_failed_independent_geometry"] += 1
                continue
            if order and len(candidate):
                feature = packet[prefix + "features"][candidate]
                material = np.concatenate(
                    (np.expm1(feature[..., :2]), feature[..., 2:4]), axis=-1
                )
                material_ok = np.isclose(
                    material, proof["materials"], atol=1e-10, rtol=1e-8
                ).all(axis=(1, 2))
                same_face = np.abs(
                    np.einsum("rki,ki->rk", feature[..., 5:8], proof["normal"])
                )
                incoming = np.linalg.norm(
                    feature[..., 8:11] - proof["directions"][:-1], axis=-1
                )
                pass_certificate = (
                    material_ok
                    & (same_face >= 1 - 5e-9).all(1)
                    & (incoming <= 1e-4).all(1)
                )
                counted[f"order{order}_old_spatial_candidates_rejected"] += int(
                    (~pass_certificate).sum()
                )
                candidate = candidate[pass_certificate]
            before = len(candidate)
            candidate = candidate[~taken[candidate]]
            if len(candidate) != 1:
                counted[f"order{order}_unidentified_or_ambiguous"] += 1
                if before:
                    counted[f"order{order}_ambiguous_or_already_consumed"] += 1
                terms[
                    "actor_static_or_actor_only" if any(actor) else "unmatched_native"
                ][link] -= true.sum(0)
                continue
            r = int(candidate[0])
            taken[r] = True
            counted[f"order{order}_certified"] += 1
            est = field[r]
            if any(actor):
                terms["actor_static_or_actor_only"][link] += est - true.sum(0)
            else:
                phase = np.exp(1j * np.angle(est))
                native_phase = np.exp(1j * np.angle(true[0]))
                terms["matched_amplitude"][link] += (
                    np.abs(est) - np.abs(true[0])
                ) * phase
                terms["matched_phase"][link] += np.abs(true[0]) * (phase - native_phase)
                terms["extra_native_coherent_records"][link] -= true[1:].sum(0)
        for i in np.flatnonzero(current & ~taken):
            k = int(links[i])
            dest = (k // nt, 0, reverse[k % nt])
            tag = (
                "actor_static_or_actor_only"
                if order and packet[prefix + "actor"][i]
                else "additional_finite_geometry"
            )
            terms[tag][dest] += field[i]
    np.testing.assert_allclose(archived, native, rtol=3e-5, atol=2e-10)
    np.testing.assert_allclose(
        sum(terms.values()), geometry - archived, atol=8e-15, rtol=1e-11
    )
    return dict(
        counts=counted, **field_breakdown(terms, archived, geometry - archived)
    ), terms
