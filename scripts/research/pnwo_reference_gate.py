"""Summarize budget agreement separately from physical identity evidence."""

import argparse
import json
from pathlib import Path

from nwt_accel_pipeline import atomic_json, digest
from pnwo_reference import EXTENSION_GROUPS


def convergence(rows):
    relative = [
        v["relative_error"]
        for v in rows["raw_action_delta"].values()
        if v["reference_action_energy_fraction"] > 1.12e-13
    ]
    csi = max(v["nmse"] for v in rows["absolute"].values())
    delta = max(relative) if relative else None
    regret = rows["decisions"]["regret_bits_per_s_Hz"]
    return dict(
        max_CSI_NMSE=csi,
        max_resolved_delta_NMSE=delta,
        resolved_action_count=len(relative),
        action_regret=regret,
        pass_agreement=csi < 0.01
        and delta is not None
        and delta < 0.1
        and regret <= 1e-4,
    )


def report(path):
    # Separate admission of a provisional budget from authoritative labels.
    plan = dict(
        status="high_budget_comparison_missing",
        existing_release="Keep raw M=504, existing test split, and all unmodified CIR and physical provenance.",
        unresolved_action_energy_fraction=1.12e-13,
        gates=dict(CSI_NMSE=0.01, delta_NMSE=0.1, action_regret_bits_per_s_Hz=1e-4),
        physical_audit=[
            "Keep ordered interaction type, object and primitive IDs, hit points, material law, TX/RX poses and polarization.",
            "Store the projected raw CIR and link all rows to separately certified finite continuous identities.",
            "Preserve multirecord ambiguities with a reason; do not make a modified or averaged native label.",
            "Record samples_per_src, path cap, interaction flags, seed, SDK revision and emitter chunk; use instrumented candidate counts when attributing saturation.",
            "Hold out whole environment/route groups; report direct, independently certified single-path and raw-CSI metrics separately.",
        ],
        next_release=dict(
            candidate_environments=250,
            states_per_environment=8,
            full64_original_groups=160,
            reduced_groups=90,
            selection="Analytic pilot and two-seed, two-budget agreement on both matched high-budget groups first.",
        ),
    )
    if not path.is_file():
        return plan
    raw = json.loads(path.read_text())
    if set(raw["groups"]) != set(EXTENSION_GROUPS):
        raise ValueError("Comparison is missing one of the paired Full64 groups")
    pairs = {}
    for group, profiles in raw["groups"].items():
        required = (
            "ref1000000s42_compare1000000s43",
            "ref2000000s42_compare2000000s43",
            "ref2000000s42_compare1000000s42",
        )
        measured = {
            name: convergence(profiles[name]["comparison"]) for name in required
        }
        extra = convergence(profiles["ref2000000s42_compare500000s42"]["comparison"])
        ok = all(v["pass_agreement"] for v in measured.values())
        pairs[group] = dict(
            required=measured, agreement_1m_vs_2m=ok, agreement_500k_vs_2m=extra
        )
    plan.update(
        status="paired_agreement_review"
        if all(p["agreement_1m_vs_2m"] for p in pairs.values())
        else "paired_budget_disagreement",
        comparison_sha256=digest(path),
        groups=pairs,
        execution=raw.get("execution"),
    )
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new gate report")
    atomic_json(a.out, report(a.comparison))


if __name__ == "__main__":
    main()
