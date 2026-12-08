"""Summarize the frozen experiments and keep physical scopes distinct."""

from pathlib import Path
from statistics import mean,median

import numpy as np

from dcn2_capture import OUT,read
from wiwo_ma.neural_sim_v3.native import digest,write_json


def stats(a):
    return dict(n=len(a),median=float(np.median(a)),mean=float(np.mean(a)),
                p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)))


def summarize_block(group):
    ds=[p for row in group for p in row["pairs"]]
    csi=[p["csi_nmse"] for row in group for p in row["cases"]]
    actual=[v for row in group for v in row["action_raw"]["native"]]
    rate=[v for row in group for v in row["action_raw"]["deployed"]]
    low,middle,high=((0.,5e-7),(5e-7,1e-5),(1e-5,float("inf")))
    ranges={}
    for name,(a,b) in zip(("low","middle","high"),(low,middle,high),strict=True):
        found=[p for p in ds if a<=p["energy"]<b]
        if found:
            ranges[name]=dict(energy=stats([p["energy"] for p in found]),
                              nmse=stats([p["delta_nmse"] for p in found]),
                              abs_error=stats([p["abs_error"] for p in found]))
    return dict(groups=len(group),CSI_group_macro=mean(row["CSI_global"] for row in group),CSI=stats(csi),
                delta=stats([p["delta_nmse"] for p in ds]),delta_abs_error=stats([p["abs_error"] for p in ds]),
                phase_P95_macro=mean(row["phase_deg"]["p95"] for row in group),
                delta_energy_bands=ranges,reference_rate=mean(actual),deployed_rate=mean(rate),
                deployed_loss_fraction=1-mean(rate)/mean(actual),
                choice_regret=stats([row["action_raw"]["chosen_action_regret"] for row in group]),
                beam_regret=stats([row["action_raw"]["chosen_beam_regret"] for row in group]),
                top1=mean(int(row["action_raw"]["chosen"]==row["action_raw"]["oracle"]) for row in group),
                top2=mean(int(row["action_raw"]["top2_hit"]) for row in group),
                Spearman=mean(row["spearman"]["mean"] for row in group),
                Kendall_pair_sign=mean(row["kendall_without_ties"] for row in group if row["kendall_without_ties"] is not None),
                false_weak_energy=sum(row["weak_predicted_energy"] for row in group))


def field(out):
    results={}
    for p in sorted(out.glob("model-*/evaluation.json")):
        info=read(p)
        name=p.parent.name
        target=read(p.parent/"fit.json")
        assert digest(p.parent/"frozen.pt")==target["checkpoint_sha256"]==info["checkpoint_sha256"]
        report={}
        for fold in ("train","pose","region","route"):
            f=[r for r in info["rows"] if r["fold"]==fold]
            report[fold]={band:summarize_block([r["estimates"][band] for r in f]) for band in ("off","on")}
            env=[r["environment"] for r in f]
            report[fold]["paired_actor"]=dict(
                actor_delta_macro_median=median(e["actor_delta_nmse"]["median"] for e in env),
                static_modulation_nmse_median=median(e["static_modulation_nmse"] for e in env),
                new_coherent_field_nmse_median=median(e["new_coherent_field_nmse"] for e in env),
                actor_energy_recall_macro=mean(e["actor_energy_recall"] for e in env),
                false_actor_links=sum(e["false_actor_link_count"] for e in env),
                false_actor_energy=sum(e["false_actor_energy"] for e in env))
        results[name]=dict(parameters=info["spec"]["parameters"],fit_wall_s=info["spec"]["wall_s"],
                           warm_epoch_median_s=(median(x["wall_s"] for x in info["spec"]["epochs_trace"][1:])
                               if len(info["spec"]["epochs_trace"])>1 else None),report=report,
                           gpu=info["spec"]["resources"],checkpoint_sha256=target["checkpoint_sha256"])
    return results


def main():
    out=OUT
    manifest=read(out/"dataset"/"manifest.json")
    plan=read(out/"plan.json")
    assert manifest["native_plan_sha256"]==digest(out/"plan.json")
    runs=[read(p) for p in sorted(out.glob("native/lane-*/run.json"))]
    assert len(runs)==4 and all(r["status"]=="completed" for r in runs)
    native=[x for run in runs for x in run["rows"].values()]
    assert len(native)==128
    probes=[read(x) for x in sorted((out/"probe-200k").glob("*/run.json"))]
    known=[r for r in probes if r["status"]=="completed"]
    times=[x["solve_wall_s"] for x in native]
    long=read(out/"long-native/run.json")
    fields=field(out)
    sources={x.name:digest(x) for x in sorted(Path(__file__).parent.glob("dcn2_*.py"))}
    output=out/"study-receipt.json"
    write_json(output,dict(data=dict(actual_states=len(native),full64_pairs=64,groups=len(plan["groups"]),
               folds=manifest["split_counts"],inside_pairs=sum(x["actor"] for x in native),
               independent_new_actor_routes=4,original_budget=manifest["rt"],
               cfr_relative_error_max=max(r["cfr_nmse_max"] for r in manifest["groups"]),
               disk_bytes=sum(p.stat().st_size for p in (out/"native").rglob("*") if p.is_file()),
               gpu_allocator_peak=max(x["allocator_watermark_bytes"] for x in native),
               trace_seconds=stats(times),max_parallel_worker_s=max(r["wall_s"] for r in runs),
               aggregate_worker_GPU_hours=sum(r["wall_s"] for r in runs)/3600,
               extra_repeat_states=sum(len(x["records"]) for x in known),
               post_freeze_distinct_route_states=len(long["states"]),
               post_freeze_native_wall_s=long["wall_s"],
               total_actual_native_solves=len(native)+sum(len(x["records"]) for x in known)+len(long["states"]),
               additional_probe_GPU_hours=sum(x["wall_s"] for x in known)/3600),
               fields=fields,sources=sources,
               vault="Two original sealed V3 routes unused. New V3-03 site evaluated only after fit, using same no-atlas LOS extrapolation for all models.",
               artifacts={str(x.relative_to(out)):digest(x) for x in sorted(out.rglob("*.json"))
                          if x.name not in ("native-config.json","receipt.json","physical-state.json","study-receipt.json")
                          and "logs" not in x.parts},scope="Macro CSI equals mean of per-group global NMSE. Action ratios use all candidates, including low-energy differences."))


if __name__=="__main__":
    main()
