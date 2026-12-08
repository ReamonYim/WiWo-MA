"""Verify original studies and all committed files of this independent study."""

import argparse
from collections import Counter
from itertools import chain
from pathlib import Path
import statistics

from dcn4_city import ROOT, digest, read, write_json
from pnwo_cir_capture import STUDY
from ssnaes_capture import verified
from ssnaes_domain import OUT, V4


def file_hashes(root, paths):
    return {str(p.relative_to(root)): digest(p) for p in sorted(paths) if p.is_file()}


def issue(out):
    target = out / "study-receipt.json"
    if target.exists():
        raise FileExistsError(target)
    evidence = ("long-holdout/result.json", "strong-actor-probe/result.json",
                "timing-continuous-affinity.json", "timing-branch.json", "propagation-timing.json",
                "stress-1000.json", "stress-10000.json", "resident-output-parity.json", "mechanical-equivalence.json")
    for item in evidence:
        if not (out / item).is_file():
            raise FileNotFoundError(out / item)
    domain = out / "scenario-domain.json"
    domain_hash = digest(domain)
    shards = out / "capture-shards.json"
    frozen = read(domain)
    spec = {p["id"]: p for p in frozen["episodes"]}
    tra = {i for i, p in spec.items() if p["split"] == "train"}
    history = read(V4 / "study-receipt.json")
    for branch, root in (("hashes", V4), ("sources", ROOT / "scripts/research")):
        for p, expected in history[branch].items():
            assert digest(root / p) == expected, (branch, p)
    assert digest(STUDY / "plan.json") == frozen["capture_source"]
    assert digest(V4 / "study-receipt.json") == frozen["calibration_receipt"]

    plan = {}
    for i, p in spec.items():
        f = out / "plans" / f"{i}.json"
        assert digest(f) == p["plan_sha256"]
        v = read(f)
        plan[i] = {f"step-{x['step']:03d}": x["state_sha256"] for x in v["frames"]}
        plan[i].update({f"branch-{j:02d}": x["state_sha256"] for j, x in enumerate(v["branches"])})

    checked = set()
    lanes = []
    complete_cir = 0
    all_native = []
    paths_for_receipt = [domain, shards]
    for lane in range(4):
        folder = out / "native" / f"lane-{lane}"
        committed = folder / "run.json"
        run = read(committed)
        assert run["status"] == "completed" and run["domain_sha256"] == domain_hash
        assert run["shards_sha256"] == digest(shards)
        assert run["native_rt_sha256"] == digest(ROOT / "src/wiwo_ma/platform/native_rt.py")
        paths_for_receipt.append(committed)
        rows = []
        for episode, entries in run["episodes"].items():
            for key, p in entries.items():
                assert (episode, key) not in checked
                item = folder / episode / key
                assert read(item / "receipt.json") == p
                verified(item, p, plan[episode][key], spec[episode]["plan_sha256"])
                checked.add((episode,key))
                complete_cir += bool(p["complete_CIR"])
                rows.append(p)
        all_native.extend(rows)
        lanes.append(dict(gpu=run["gpu"],states=len(rows),wall_s=run["wall_s"],
                          solve_s=sum(p["solve_wall_s"] for p in rows),
                          peak_native_watermark_bytes=max(p["allocator_watermark_bytes"] for p in rows)))
    assert checked == {(id, key) for id, keys in plan.items() for key in keys}
    assert len(checked) == 516

    manifest = read(out / "dataset/manifest.json")
    assert manifest["domain_sha256"] == domain_hash
    for p in manifest["episodes"]:
        assert spec[p["id"]]["split"] == p["split"]
        assert digest(out / "dataset" / p["source"]) == p["source_sha256"]
        assert digest(out / "dataset" / p["anchor"]) == p["initial_anchor_sha256"]
        base = out / "physics" / p["id"]
        physical = read(base.with_suffix(".json"))
        assert digest(base.with_suffix(".npz")) == physical["sha256"]
        assert physical["anchor_sha256"] == p["initial_anchor_sha256"]
    for name in ("branches", "reconvergent"):
        base = out / "paths" / name
        assert digest(base.with_suffix(".npz")) == read(base.with_suffix(".json"))["sha256"]
    fits = read(out / "fit/index.json")["variants"]
    for fit in fits:
        size = fit["n_episodes"]
        assert set(fit["episodes"]) <= tra and len(fit["episodes"]) == size
        ck = out / "fit" / f"episodes-{size}" / "weights.pt"
        assert digest(ck) == fit["weights_sha256"]
        paths_for_receipt.append(ck)

    extra = out / "long-holdout"
    extra_count = 0
    if (extra / "result.json").exists():
        plan_hashes = read(extra / "plan.json")["state_sha256"]
        for key, p in read(extra / "result.json")["native_receipts"].items():
            item = extra / f"step-{int(key):04d}"
            assert p == read(item / "receipt.json")
            assert p["physical_sha256"] == plan_hashes[key]
            assert digest(item / "channel.npz") == p["CSI_sha256"]
            for name, q in p["paths"].items():
                assert digest(item / name) == q["sha256"]
            extra_count += 1
        assert digest(extra / "predictions.npz") == read(extra / "prediction-commit.json")["prediction_sha256"]

    probe = out / "strong-actor-probe"
    probe_s = 0.
    probe_count = 0
    if (probe / "result.json").exists():
        for variant in (100000,200000):
            root = probe / str(variant)
            source = root / "plan.json"
            spec_hashes = read(source)["physical_hashes"]
            for t, key in spec_hashes.items():
                if int(t) == 0:
                    continue
                item = root / f"step-{int(t):02d}"
                p = read(item / "receipt.json")
                assert key == p["physical_sha256"] and digest(source) == p["plan_sha256"]
                assert digest(item / "channel.npz") == p["CSI_sha256"]
                for name, q in p["paths"].items():
                    assert digest(item / name) == q["sha256"]
                probe_count += 1
                probe_s += p["solve_wall_s"]
        assert probe_count == read(probe / "result.json")["new_native_solves"]

    rows = [p for key, p in spec.items() for v in plan[key] if v.startswith("step-")]
    distinct_frames = {v for episode in plan.values() for k, v in episode.items() if k.startswith("step-")}
    assert len(rows) == frozen["physical_hashes"] == len(distinct_frames)
    paths_for_receipt.extend(chain(out.glob("*.json"), out.glob("certified-*.npz"),
                                   out.glob("evaluation/*.json"), out.glob("long-holdout/*.json"),
                                   probe.glob("**/*.json"),
                                   out.glob("paths/*.json"), out.glob("fit/**/*.json"),
                                   out.glob("dataset/*.json"), out.glob("plans/*.json"), out.glob("physics/*.json")))
    conclusions = dict(complete_platform_acceptance=False,
                       scope="Town02 one validated scene and a sampled subset of its mechanical domain",
                       workload="Full64, dynamic actors reproduced at original speed", online_native_rt=0,
                       timing_superseded={"timing-continuous.json":"timing-continuous-affinity.json"})
    summary = dict(
        raw_commits=len(checked), trajectory_states=len(rows), extra_sparse_rollout_solves=extra_count,
        paired_strong_Actor_solves=probe_count, paired_strong_Actor_solve_GPU_s=probe_s,
        total_new_native_solves=len(checked)+extra_count+probe_count,
        dense_trajectories_by_split=Counter(p["split"] for p in spec.values()),
        dense_frames_by_split={split: sum(p["count"] for p in spec.values() if p["split"] == split)
                               for split in ("train", "validation", "test")},
        trajectories_by_type=Counter(p["kind"] for p in spec.values()), complete_cir_frames=complete_cir,
        native_GPU_hours=sum(p["wall_s"] for p in lanes)/3600,
        pure_native_solve_GPU_hours=sum(p["solve_s"] for p in lanes)/3600,
        native_lanes=lanes, native_median_s=statistics.median(p["solve_wall_s"] for p in all_native),
        native_artifact_bytes=sum(p.stat().st_size for p in (out / "native").rglob("*") if p.is_file()),
        max_CIR_CFR_NMSE=max(p["max_CIR_to_CFR_NMSE"] for p in manifest["episodes"]),
    )
    write_json(target, dict(data=summary, conclusions=conclusions,
                            historical_v4_receipt_sha256=digest(V4 / "study-receipt.json"),
                            historical_V4_artifacts_verified=len(history["hashes"]),
                            historical_V4_sources_verified=len(history["sources"]),
                            outputs=file_hashes(out, set(paths_for_receipt)),
                            code=file_hashes(ROOT, chain((ROOT / "scripts/research").glob("ssnaes_*"),
                                                        (ROOT / "tests/scene_specific_action_evolution_v1").glob("*.py")))))
    print(target, len(checked), extra_count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    issue(parser.parse_args().out)
