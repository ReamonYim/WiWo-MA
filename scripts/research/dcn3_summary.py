"""Verify and summarize the completed DC-NWFS V3 experiment archives."""

import argparse
from pathlib import Path
from statistics import mean, median

from dcn2_summary import stats, summarize_block
from dcn3_capture import OUT, physical_hash, read
from wiwo_ma.neural_sim_v3.native import digest, write_json


def model_report(root):
    experiments = {}
    for path in sorted(root.glob("model-*/evaluation.json")):
        fit = read(path.parent / "fit.json")
        evaluation = read(path)
        assert digest(path.parent / "frozen.pt") == fit["checkpoint_sha256"] == evaluation["checkpoint_sha256"]
        assert digest(root / "dataset" / "manifest.json") == fit["dataset_sha256"]
        rows = evaluation["rows"]
        blocks = {}
        for fold, records in (
            ("train", [r for r in rows if r["fold"] == "train"]),
            ("pose", [r for r in rows if r["fold"] == "pose"]),
            ("region", [r for r in rows if r["fold"] == "region"]),
            ("common_pose", [r for r in rows if r["group"] == "cert-12"]),
        ):
            if not records:
                continue
            blocks[fold] = {
                band: summarize_block([r["estimates"][band] for r in records])
                for band in ("on", "off")
            }
            env = [r["environment"] for r in records]
            blocks[fold]["paired_actor"] = dict(
                group_ids=[r["group"] for r in records],
                actor_delta_median=median(x["actor_delta_nmse"]["median"] for x in env),
                static_modulation_median=median(x["static_modulation_nmse"] for x in env),
                new_field_nmse_median=median(x["new_coherent_field_nmse"] for x in env),
                native_actor_energy_recall_macro=mean(x["actor_energy_recall"] for x in env),
                false_actor_links=sum(x["false_actor_link_count"] for x in env),
                false_actor_energy=sum(x["false_actor_energy"] for x in env),
                geometry={
                    k: sum(r["geometry"][k] for r in records)
                    for k in records[0]["geometry"] if k != "all_kernel_differences"
                },
            )
        experiments[path.parent.name] = dict(
            parameters=fit["model_parameters"], fit_wall_s=fit["train_wall_s"],
            fit_groups=len(fit["native_fit_groups"]), hardware=fit["hardware"], folds=blocks,
        )
    return experiments


def verified_capture(root):
    plan = root / "plan.json"
    dataset = read(root / "dataset" / "manifest.json")
    lanes = [read(x) for x in sorted((root / "native").glob("lane-*/run.json"))]
    assert len(lanes) == 4 and all(r["status"] == "completed" and r["plan_sha256"] == digest(plan) for r in lanes)
    fresh = {}
    for lane in lanes:
        for key, row in lane["rows"].items():
            assert key not in fresh
            entry = root / "native" / f"lane-{lane['lane']}" / key
            assert digest(entry / "channel.npz") == row["CSI_sha256"]
            assert physical_hash(read(entry / "physical-state.json")) == row["physical_sha256"]
            for name, item in row["paths"].items():
                assert digest(entry / name) == item["sha256"]
            fresh[key] = row
    assert len(fresh) == read(plan)["states"] == 128
    probes = [read(p) for p in sorted((root / "probe-200k").glob("*/run.json"))]
    assert len(probes) == 2 and all(x["status"] == "completed" for x in probes)
    count = sum(len(x["records"]) for x in probes)
    assert count == 8
    checks = {mode: read(root / "holdout" / mode / "result.json") for mode in ("trajectory", "policy")}
    for mode, result in checks.items():
        trial = root / "holdout" / mode
        selection = read(trial / "frozen-policy.json")
        assert digest(trial / "predictions.npz") == selection["prediction_sha256"]
        assert digest(trial / "frozen-policy.json") == result["policy_sha256"]
        assert digest(root / "model-learn" / "frozen.pt") == result["model_sha256"]
        for stamp, receipt in result["cases"].items():
            assert digest(trial / stamp / "channel.npz") == receipt["CSI_sha256"]
            for name, blob in receipt["paths"].items():
                assert digest(trial / stamp / name) == blob["sha256"]
    native_cases = list(fresh.values())
    checks_count = sum(len(x["cases"]) for x in checks.values())
    return dict(
        new_training_collection_states=len(fresh), on_off_pairs=len(fresh) // 2,
        new_development_groups=len(read(plan)["groups"]), raw_budget=dataset["rt"],
        splits=dataset["split_counts"], prepared_groups=len(dataset["groups"]),
        older_training_states=80, measured_new_reference_repeats=count,
        new_post_freeze_states=checks_count, total_native_solves=len(fresh) + count + checks_count,
        distinct_new_endpoints=len(fresh) + checks_count,
        route_holdout_states=len(checks["trajectory"]["cases"]), policy_states=len(checks["policy"]["cases"]),
        max_CIR_to_CFR_NMSE=max(r["cfr_nmse_max"] for r in dataset["groups"]),
        solver_wall_s=stats([r["solve_wall_s"] for r in native_cases]),
        acquisition_worker_s=[r["wall_s"] for r in lanes],
        worker_gpu_hours=sum(r["wall_s"] for r in lanes) / 3600,
        extra_probe_worker_gpu_hours=sum(x["wall_s"] for x in probes) / 3600,
        post_freeze_worker_gpu_hours=sum(x["wall_s"] for x in checks.values()) / 3600,
        peak_DrJit_allocator_bytes=max(r["allocator_watermark_bytes"] for r in native_cases),
        native_archive_bytes=sum(p.stat().st_size for p in (root / "native").rglob("*") if p.is_file()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    root = args.out
    output = args.receipt or root / "study-receipt.json"
    if output.exists():
        raise FileExistsError(output)
    sources = Path(__file__).parent
    archive = (
        "plan.json", "holdout-plan.json", "actor-bvh.json", "actor-ray-parity.json", "dataset/manifest.json",
        "dynamic-oracle.json", "post-freeze-diagnostics.json", "layout-adaptation.json", "reference-audit.json",
        "timing-v3-packed.json", "stress-10000-normal-packed.json",
        "endpoint-equivalence.json", "stress-1000-normal-packed.json", "decision-audit.json",
        "holdout/trajectory/result.json", "holdout/policy/result.json", "holdout/paired-models.json",
        "holdout/trajectory/witness-visibility.json",
    )
    early_runs = ("timing-equivalence-v2.json", "timing-v3.json", "stress-1000-normal.json", "stress-10000-normal.json")
    write_json(output, dict(
        collection=verified_capture(root), models=model_report(root),
        artifacts={key: digest(root / key) for key in (*archive, *(k for k in early_runs if (root / k).is_file()))},
        sources={p.name: digest(p) for p in sorted(sources.glob("dcn3_*.py"))},
        scope="Development split by complete event; only the post-freeze route is independent of all V3 fitting.",
    ))


if __name__ == "__main__":
    main()
