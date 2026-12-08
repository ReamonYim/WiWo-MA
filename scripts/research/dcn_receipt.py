"""Bind completed capture, fit, validation and timing evidence for this study."""

from pathlib import Path
from statistics import median

from dcn_capture import OUT, read
from wiwo_ma.neural_sim_v3.native import digest, write_json


def collect(root):
    files = [
        "plan.json", "archive-audit.json", "static-span-oracle.json", "dynamic-span-oracle.json",
        "static-reference-attribution.json", "reference-static-200000/run.json", "v4-phase-parity.json",
        "graphs.json", "live.json", "live-graph.json", "live-resident.json", "stress-1000.json",
        "stress-1000-resident.json", "field-budget-sensitivity.json",
        "static-physical/deployment.json", "dynamic-physical/deployment.json",
        "static-physical/replay-region.json", "static-physical/replay-validation.json",
        "dynamic-physical/replay-validation.json", "dynamic-composition-audit.json",
    ]
    files.extend(str(x.relative_to(root)) for x in sorted(root.glob("*/manifest.json")))
    fits = {}
    for path in sorted(root.glob("*/results.json")):
        run = read(path)
        fold = run["measures"]["validation"]
        fits[path.parent.name] = dict(CSI=fold["CSI_global"], CSI_by_state=fold["CSI_NMSE"],
                                     delta=fold["delta_NMSE"], phase_deg=fold["phase_deg"],
                                     native_deployed_rate=fold["deployed_sumrate"],
                                     MRT_regret=fold["MRT_regret"], ranking_regret=fold["choice_regret"],
                                     parameters=run["parameters"], full_run_s=run["wall_s"],
                                     resources=run["resources"])
        if (path.parent / "checkpoint.pt").is_file():
            assert digest(path.parent / "checkpoint.pt") == run["checkpoint_sha256"]
        files.append(str(path.relative_to(root)))
    files.extend(str(x.relative_to(root)) for x in sorted(root.glob("*/region.json")))
    files.extend(str(x.relative_to(root)) for x in sorted(root.glob("*/latency.json")))
    lanes = sorted(root.glob("static-native/lane-*/run.json"))
    runs = [read(x) for x in lanes]
    assert len(runs) == 4 and all(x["status"] == "completed" and len(x["states"]) == 8 for x in runs)
    evidence = [x for row in runs for x in row["states"].values()]
    uncertainty = read(root/"reference-static-200000/run.json")
    assert uncertainty["status"] == "completed" and len(uncertainty["records"]) == 4
    measured = dict(
        new_unique_static_states=len(evidence), new_distinct_groups=8, new_dynamic_states=0,
        previous_open_dynamic_states=12, extra_references_at_same_states=4,
        native_solve_count=36, native_worker_wall_seconds=sum(x["wall_s"] for x in runs) + uncertainty["wall_s"],
        pilot_parallel_worst_lane_seconds=max(x["wall_s"] for x in runs),
        static_steady_median_s=median(y["solve_wall_s"] for x in runs for y in list(x["states"].values())[1:]),
        native_peak_allocator_bytes=max(x["allocator_watermark_bytes"] for x in evidence + uncertainty["records"]),
        static_bytes=sum(path.stat().st_size for path in (root/"static-native").rglob("*") if path.is_file()),
        reference_bytes=sum(path.stat().st_size for path in (root/"reference-static-200000").rglob("*") if path.is_file()))
    files.extend(str(p.relative_to(root)) for p in lanes)
    source_root = Path(__file__).resolve().parent
    sources = {str(x.name):digest(x) for x in sorted(source_root.glob("dcn_*.py"))}
    static = fits["static-physical"]
    holdout = read(root/"static-physical/region.json")["metrics"]
    stress = read(root/"stress-1000-resident.json")
    write_json(root/"study-receipt.json",dict(
        captures=measured,fits=fits, files={p:digest(root/p) for p in sorted(set(files))},
        sources=sources, stage_A=dict(local_static_CSI_le_0_01=static["CSI"] <= .01,
            delta_gate=static["delta"]["median"] <= .05 and static["delta"]["p95"] <= .10,
            region_gate=holdout["CSI_global"] <= .01),
        stage_B=dict(geometry_bound_dynamic_block_prototype=True, independent_route_generalization=False),
        stage_D=dict(continuous_runtime_steps=stress["steps"], paired_long_native_reference=False,
                     large_scale_policy_training_gate=False),
        preserved_blind_routes=read(root/"archive-audit.json")["sealed_v3_routes"]))


if __name__=="__main__":
    collect(OUT)
