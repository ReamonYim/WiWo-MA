"""Verify V4 committed archives and produce the machine-readable study receipt."""

import argparse
from pathlib import Path

import numpy as np

from dcn2_capture import physical_hash, verify
from dcn4_city import OUT, ROOT, V3, digest, read, write_json


def check_files(root, receipt):
    assert digest(root/"channel.npz")==receipt["CSI_sha256"]
    for name, ref in receipt["paths"].items():
        assert digest(root/name)==ref["sha256"]


def archive(root):
    plan = root/"plan.json"
    native = []
    stored=0
    previous = read(V3/"final-study-receipt.json")
    for f,c in previous["artifacts"].items():
        assert digest(V3/f)==c,f
    for f,c in previous["sources"].items():
        assert digest(ROOT/"scripts/research"/f)==c,f
    for lane in sorted((root/"native").glob("lane-*/run.json")):
        run = read(lane)
        assert run["status"]=="completed" and run["plan_sha256"]==digest(plan)
        for key, row in run["rows"].items():
            p = lane.parent/key
            verify(p, row, row["physical_sha256"], digest(plan))
            check_files(p, row)
            stored += 1
        native.append(run)
    assert len(native)==4 and stored==128==read(plan)["states"]
    dataset = read(root/"data/manifest.json")
    for item in dataset["groups"]:
        assert digest(root/"data"/item["filename"])==item["sha256"]
    fit = read(root/"fit"/"fit.json")
    assert digest(root/"fit/field.pt")==fit["checkpoint"]
    assert set(fit["groups"])=={r["group"] for r in dataset["groups"] if r["fold"]=="train"}

    cases = {physical_hash(read(file)) for file in (root/"native").glob("lane-*/*/physical-state.json")}
    extra = []
    count = 0
    for folder in (root/"probe-200k").glob("*/run.json"):
        run = read(folder)
        assert run["status"]=="completed"
        for name, proof in run["records"].items():
            check_files(folder.parent/name, proof)
        count+=len(run["records"])
        extra.append(dict(path=str(folder.relative_to(root)), records=len(run["records"]), worker_s=run["wall_s"]))
    checks = []
    for branch, path in ((tag,root/"holdout"/tag) for tag in ("route","policy")):
        done = read(path/"result.json")
        lock = read(path/"predictions-commit.json")
        assert fit["checkpoint"]==lock["checkpoint_sha256"]
        assert digest(path/"predictions.npz")==lock["prediction_sha256"]
        assert done["native_before_predictions"]==0
        for key, row in done["cases"].items():
            check_files(path/key, row["raw"])
            cases.add(physical_hash(read(path/key/"physical-state.json")))
        checks.append(dict(branch=branch, n=len(done["cases"]), time=done["seconds"]))
    ladder = root/"mechanical-ladder"
    scale = read(ladder/"result.json")
    for key, rc in scale["records"].items():
        check_files(ladder/key, rc)
        cases.add(physical_hash(read(ladder/key/"physical-state.json")))
    samples = [r["solve_wall_s"] for a in native for r in a["rows"].values()]
    return dict(
        native_new_states=stored, extra_budget_solves=count, offline_frozen_checks=checks,
        mechanical_ladder_states=len(scale["records"]), native_total_solves=stored+count+len(scale["records"])+sum(x["n"] for x in checks),
        unique_archived_physical_states=len(cases), four_gpu_lane_wall_s=[r["wall_s"] for r in native],
        four_gpu_worker_hours=sum(r["wall_s"] for r in native)/3600,
        native_state_s={"median":np.median(samples),"p95":np.quantile(samples,.95)},
        peak_allocator_bytes=max(r["allocator_watermark_bytes"] for a in native for r in a["rows"].values()),
        raw_native_bytes=sum(f.stat().st_size for f in (root/"native").rglob("*") if f.is_file()),
        max_CFR_audit=max(x["CFR_NMSE_max"] for x in dataset["groups"]), additional=extra,
    )


def receipt(root):
    target = root/"study-receipt.json"
    if target.exists():
        raise FileExistsError(target)
    numbers = archive(root)
    listed = (
        "plan.json", "static-bvh.json", "actor-faces.json", "actor-rejection.json", "cert15-audit.json",
        "actor-dictionary.json", "data/manifest.json", "fit/fit.json", "fit/field.pt",
        "evaluation/results.json", "reference-audit.json", "multiplicity-audit.json",
        "numeric-parity.json", "motion-decomposition.json", "visibility-parity.json", "gpu-components.json",
        "rzf.json", "holdout-plan.json", "holdout/route/result.json", "holdout/policy/result.json",
        "holdout/paired-baselines.json",
        "mechanical-ladder/result.json", "timing-continuous.json", "timing-branch.json",
        "stress-1000.json", "stress-10000.json",
    )
    optional = tuple(p for p in ("stress-telemetry.json",) if (root/p).is_file())
    write_json(target, dict(data=numbers, hashes={p:digest(root/p) for p in (*listed, *optional)},
                            earlier_receipt_sha256=digest(V3/"final-study-receipt.json"),
                            sources={p.name:digest(p) for p in sorted(Path(__file__).parent.glob("dcn4_*"))
                                     if p.suffix in (".py", ".sh")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    receipt(p.parse_args().out)
