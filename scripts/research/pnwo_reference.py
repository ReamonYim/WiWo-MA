"""Audit finished native solves and isolate discovery from same-key multiplicity."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from nwt_accel_pipeline import atomic_json, digest, event
from nwt_production import RUN_ROOT
import nwt_reference_convergence as rt
from nwt_reference_isolated import run_isolated, verify_commits
from wiwo_ma.platform.config import frequency_offsets


EXTENSION_GROUPS = ["full64:train:train-000001", "full64:validation:validation-000000"]


def attribution(reference, query, freq):
    """Signed, coherent difference of matched, novel, and same-key extra slots."""
    rh, r = reference
    qh, q = query
    names = (
        "matched_field_shift",
        "new_identity",
        "lost_identity",
        "same_key_slot_change",
    )
    components = {key: np.zeros_like(rh, dtype=np.complex128) for key in names}
    used_r, used_q = set(), set()
    classified = {name: 0 for name in names}

    def field(row):
        return row[1] * np.exp(-2j * np.pi * row[2] * freq)

    for key, a, b, _, _ in rt.min_vertex_pairs(r, q):
        components["matched_field_shift"][key[:3]] += field(b) - field(a)
        used_r.add(id(a))
        used_q.add(id(b))
        classified["matched_field_shift"] += 1
    for source, other, old, seen, sign in (
        (q, r, "new_identity", used_q, 1),
        (r, q, "lost_identity", used_r, -1),
    ):
        for key, rows in source.items():
            kind = "same_key_slot_change" if key in other else old
            for row in rows:
                if id(row) not in seen:
                    components[kind][key[:3]] += sign * field(row)
                    classified[kind] += 1
    original = qh.astype(np.complex128) - rh
    return dict(
        rows=classified, **attribution_metrics(components, original, rh)
    ), components


def attribution_metrics(components, error, reference):
    norm = max(float(np.vdot(reference, reference).real), 1e-30)
    energy = {name: float(np.vdot(a, a).real) / norm for name, a in components.items()}
    total = float(np.vdot(error, error).real) / norm
    summed = sum(components.values())
    return dict(
        component_relative_energy=energy,
        total_nmse=total,
        signed_cross_and_roundoff=total - sum(energy.values()),
        coherent_reconstruction_error_fraction=float(
            np.vdot(summed - error, summed - error).real
        )
        / norm,
    )


def compare_attribution(ref, query, offsets):
    phases = {tag: attribution(ref[tag], query[tag], offsets) for tag in rt.TAGS}
    h0 = ref["control"][0].astype(np.complex128)
    q0 = query["control"][0].astype(np.complex128)
    ctrl = phases["control"][1]
    actions = {}
    for tag in rt.TAGS[1:]:
        h = ref[tag][0].astype(np.complex128) - h0
        q = query[tag][0].astype(np.complex128) - q0
        fields = {k: v - ctrl[k] for k, v in phases[tag][1].items()}
        actions[tag] = attribution_metrics(fields, q - h, h)
    return dict(
        CSI={tag: row for tag, (row, _) in phases.items()}, action_delta=actions
    )


def audit(folder, analysis):
    run = json.loads((folder / "run.json").read_text())
    old = json.loads(analysis.read_text())
    if (
        run["status"] != "completed"
        or len(run["solves"]) != 63
        or old["run_sha256"] != digest(folder / "run.json")
    ):
        raise ValueError(
            "Require the original complete 63-solve campaign and auxiliary report"
        )
    timings = {}
    groups = {}
    count = 0
    for spec in run["groups"]:
        prefix = Path(*spec.split(":"))
        prev = old["groups"][spec]
        solution = {}
        for profile in run["profiles"]:
            name = profile["name"]
            solution[name] = {}
            for tag in rt.TAGS:
                key = prefix / name / tag
                proof = run["solves"][key.as_posix()]
                cfg, h, tables = rt.load_solve(folder / key, proof)
                if (
                    cfg["rt"]["seed"] != profile["seed"]
                    or cfg["rt"]["samples_per_src"] != profile["rays"]
                ):
                    raise ValueError(f"Native ray profile mismatch: {key}")
                count += 1
                if spec.startswith("full64:"):
                    timings.setdefault(str(profile["rays"]), []).append(
                        proof["solve_wall_s"]
                    )
                solution[name][tag] = (h, rt.path_rows(tables))
        offsets = frequency_offsets(cfg).astype(np.float64)
        pairs = (
            ("nominal", "repeat"),
            ("nominal", "seed43_100k"),
            ("nominal", "seed42_200k"),
            ("nominal", "seed42_500k"),
            ("seed42_200k", "seed42_500k"),
            ("seed42_500k", "seed43_500k"),
        )
        repeated = rt.compare_states(solution["nominal"], solution["repeat"], 0.0)
        groups[spec] = dict(
            same_seed=prev["same_seed_repeat_csi_nmse_max"],
            same_seed_delta={
                tag: row["relative_error"]
                for tag, row in repeated["raw_action_delta"].items()
            },
            same_seed_path_multiset={
                tag: row["strict_multiset"]
                for tag, row in repeated["path_identity"].items()
            },
            seed_sensitivity={
                k: dict(
                    CSI={i: x["nmse"] for i, x in z["absolute"].items()},
                    delta={
                        i: x["relative_error"] for i, x in z["raw_action_delta"].items()
                    },
                    decision=z["decisions"],
                )
                for k, z in prev["same_budget_seed_sensitivity"].items()
            },
            higher_budget_comparisons={
                k: dict(
                    CSI={i: x["nmse"] for i, x in z["absolute"].items()},
                    delta={
                        i: x["relative_error"] for i, x in z["raw_action_delta"].items()
                    },
                    decision=z["decisions"],
                    paths=z["path_identity"],
                )
                for k, z in prev["comparisons"]["to_highest_completed_seed42"].items()
            },
            field_attribution={
                f"{a}_to_{b}": compare_attribution(solution[a], solution[b], offsets)
                for a, b in pairs
            },
        )
        event("verified_native_group", group=spec, solves=count)
    return dict(
        solves=count,
        run_sha256=old["run_sha256"],
        analysis_sha256=digest(analysis),
        archived_wall_s=run["total_native_wall_s"],
        full64_seconds={
            key: dict(
                n=len(values),
                median=float(np.median(values)),
                p90=float(np.quantile(values, 0.9)),
                maximum=float(np.max(values)),
            )
            for key, values in timings.items()
        },
        groups=groups,
        attribution_scope="Slot matching within 1 mm. Same-key residual includes ambiguous geometry and multiplicity.",
    )


def compare_extension(previous, extended):
    old = json.loads((previous / "run.json").read_text())
    new = json.loads((extended / "run.json").read_text())
    if new["status"] != "completed" or set(new["groups"]) - set(old["groups"]):
        raise ValueError("Use completed higher-ray runs on archived groups")
    if new.get("tx_split_validations"):
        verify_commits(extended, new, list(rt.frozen_groups(new["groups"])))
    result = {}
    for spec in new["groups"]:
        if old["source_groups"][spec] != new["source_groups"][spec]:
            raise ValueError(f"Physical inputs differ between campaigns: {spec}")
        prefix = Path(*spec.split(":"))
        solutions = {}
        for directory, manifest in ((previous, old), (extended, new)):
            for profile in manifest["profiles"]:
                if profile["rays"] < 500_000:
                    continue
                solved = {}
                for tag in rt.TAGS:
                    key = prefix / profile["name"] / tag
                    cfg, h, tables = rt.load_solve(
                        directory / key, manifest["solves"][key.as_posix()]
                    )
                    if (
                        cfg["rt"]["seed"] != profile["seed"]
                        or cfg["rt"]["samples_per_src"] != profile["rays"]
                    ):
                        raise ValueError(f"Native ray profile mismatch: {key}")
                    solved[tag] = (h, rt.path_rows(tables))
                solutions[(profile["rays"], profile["seed"])] = solved
        offsets = frequency_offsets(cfg).astype(np.float64)
        tests = {}
        for ref, cur in [
            ((n, 42), (n, 43)) for n in (500_000, 1_000_000, 2_000_000)
        ] + [
            ((1_000_000, 42), (500_000, 42)),
            ((2_000_000, 42), (500_000, 42)),
            ((2_000_000, 42), (1_000_000, 42)),
        ]:
            a, b = solutions[ref], solutions[cur]
            tests[f"ref{ref[0]}s{ref[1]}_compare{cur[0]}s{cur[1]}"] = dict(
                comparison=rt.compare_states(a, b, 1.12e-14),
                field_attribution=compare_attribution(a, b, offsets),
            )
        result[spec] = tests
    return dict(
        groups=result,
        archived_run_sha256=digest(previous / "run.json"),
        extension_run_sha256=digest(extended / "run.json"),
        execution=dict(
            source_width_by_state={
                key: proof.get("execution", {}).get("physical_chunk", 4)
                for key, proof in new["solves"].items()
            },
            tx_split_validations=new.get("tx_split_validations", {}),
            four_source_2m_limit=new.get("four_source_2m_limited"),
        ),
        scope="Paired finite-budget comparison. Highest budget is a comparison reference.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("audit")
    check.add_argument("--from-run", type=Path, required=True)
    check.add_argument("--analysis", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    extension = sub.add_parser("extend")
    extension.add_argument("--out", type=Path, required=True)
    extension.add_argument("--groups", nargs="+", default=EXTENSION_GROUPS)
    extension.add_argument("--max-seconds", type=int, default=1800)
    extension.add_argument("--disk-mib", type=int, default=1024)
    extension.add_argument("--allocator-mib", type=int, default=32768)
    extension.add_argument(
        "--resume",
        action="store_true",
        help="Revalidate and skip committed native solves",
    )
    extension.add_argument(
        "--verified-tx-split",
        action="store_true",
        help="If a fresh 2M four-source solve exceeds the cap, try a numerically gated partition",
    )
    verify = sub.add_parser("verify-extension")
    verify.add_argument("--from-run", type=Path, required=True)
    verify.add_argument("--out", type=Path, required=True)
    paired = sub.add_parser("compare-extension")
    paired.add_argument("--archive", type=Path, required=True)
    paired.add_argument("--from-run", type=Path, required=True)
    paired.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists() and not (a.command == "extend" and a.resume):
        parser.error("Always use a new output")
    if a.command == "audit":
        atomic_json(a.out, audit(a.from_run, a.analysis))
    elif a.command == "verify-extension":
        manifest = json.loads((a.from_run / "run.json").read_text())
        groups = list(rt.frozen_groups(manifest["groups"]))
        checked = verify_commits(a.from_run, manifest, groups, metrics=True)
        atomic_json(
            a.out,
            dict(
                status="passed_committed_states_only",
                committed_states=len(checked),
                manifest_status=manifest["status"],
                groups=manifest["groups"],
                expected_states=len(groups) * len(rt.TAGS) * len(manifest["profiles"]),
                original_manifest_sha256=digest(a.from_run / "run.json"),
                states=checked,
            ),
        )
    elif a.command == "compare-extension":
        atomic_json(a.out, compare_extension(a.archive, a.from_run))
    else:
        if not a.out.resolve().is_relative_to(RUN_ROOT / "accelerated/physics-study"):
            parser.error("Write the extension within the physics study")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_isolated(a)


if __name__ == "__main__":
    main()
