"""Write the verifiable V2 evidence index and the platform acceptance decisions."""

import argparse
from collections import Counter
from pathlib import Path
import statistics

from dcn4_city import ROOT, digest, read, write_json
from ssnaes_capture import verified
from ssnaes_v2_common import OUT


def issue(out):
    target=out/"study-receipt.json"
    if target.exists():
        return
    for name in ("evaluation.json","actor-independent.json","long/result.json","timing-continuous.json",
                 "timing-branch.json","stress-10000.json","operator-timing-breakdown.json"):
        if not (out/name).exists():
            raise FileNotFoundError(out/name)
    plan=read(out/"plan.json")
    p_sha=digest(out/"plan.json")
    completed=[]
    counters=Counter()
    errors=[]
    for lane in range(4):
        location=out/"native"/f"lane-{lane}"
        manifest=read(location/"run.json")
        assert manifest["completed"] and manifest["plan_sha256"]==p_sha
        assert manifest["native_source_sha256"]==digest(ROOT/"src/wiwo_ma/platform/native_rt.py")
        assert [{k:v[k] for k in ("id","index","budget")} for v in manifest["records"]]==plan["lanes"][lane]
        by_id={v["id"]:v for v in plan["trajectories"]}
        cached={}
        for row in manifest["records"]:
            q=by_id[row["id"]]
            name=row["id"]
            if name not in cached:
                f=out/"plans"/f"{name}.json"
                assert digest(f)==q["sha256"]
                cached[name]=read(f)
            expected=cached[name]["frames"][row["index"]]["state_sha256"]
            path=location/name/f"{row['index']:03d}-{row['budget']}"
            f=path/"receipt.json"
            assert digest(f)==row["receipt_sha256"]
            receipt=read(f)
            verified(path,receipt,expected,q["sha256"])
            errors.append(receipt["CIR_rebuild"]["nmse"])
            counters[str(row["budget"])]+=1
        completed.append(dict(lane=lane,solves=len(manifest["records"]),wall_s=manifest["wall_s"],
            median_s=statistics.median(v["seconds"] for v in manifest["records"])))
    assert counters==plan["counts_by_budget"]
    cert=read(out/"certification-gate.json")
    for n,h in cert["certified_receipts"].items():
        p=out/"certified"/f"{n}.json"
        d=read(p)
        assert digest(p)==h["json_sha256"] and digest(p.with_suffix(".npz"))==h["arrays"]
        for i,r in enumerate(d["frames"]):
            if "rays_sha256" in r:
                assert digest(out/"certified"/f"{n}-rays"/f"{i:03d}.npz")==r["rays_sha256"]
    settings=read(out/"fit/frozen.json")
    for name,entry in settings["models"].items():
        assert digest(out/"fit"/f"{name}.pt")==entry["sha256"]
    evaluation=read(out/"evaluation.json")
    assert evaluation["frozen_sha256"]==digest(out/"fit/frozen.json")
    report=out/"long/result.json"
    count_long=0
    if report.exists():
        long=read(report)
        count_long=long["fresh_postfreeze_solves"]
        assert count_long==len(list((out/"long").glob("lane-*/step-*/receipt.json")))
        assert digest(out/"long/predictions.npz")==long["predictions_sha256"]
        for location in (out/"long").glob("lane-*/step-*/receipt.json"):
            d=read(location)
            verified(location.parent,d,d["physical_sha256"],digest(out/"long/plan.json"))
    documented=out/"propagation-v2.json"
    speed=read(documented)["graph"]["GPU_graph_s"]["median"] if documented.exists() else None
    quality=evaluation["old_101_regression"]
    continuous=out/"timing-continuous.json"
    pressure=out/"stress-10000.json"
    loop=read(pressure)["sample"]["wall_s"]["median"] if pressure.exists() else None
    flow=(next(v["full_actions_per_second"] for v in read(continuous)["rows"] if v["size"]==128)
          if continuous.exists() else None)
    rate=quality["MRT"]
    loss=1.-rate["deployed"]["mean"]/rate["native"]["mean"]
    states=dict(native_solves=sum(counters.values()),fresh_rollout_reference=count_long,native_budget=counters,
        true_sampled_states=counters["100000"],trajectory_count=len(plan["trajectories"]),native_shards=completed,
        native_worker_GPU_hours=sum(x["wall_s"] for x in completed)/3600.,max_export_CFR_NMSE=max(errors))
    metrics=dict(CSI_NMSE=quality["CSI_global"],delta_median=quality["delta_NMSE"]["median"],
      delta_p95=quality["delta_NMSE"]["p95"],deployment_relative_loss=loss,
      spearman=evaluation["old_rank_regression"]["Spearman"],full64_GPU_seconds=speed,
      full_step_seconds=loop,throughput_128=flow)
    thresholds=dict(CSI_NMSE=.01,delta_median=.05,delta_p95=.1,deployment_relative_loss=.05,
                    spearman=.95,full64_GPU_seconds=.005,full_step_seconds=.01,throughput_128=265.6)
    flags={}
    for key,val in metrics.items():
        flags[key]=None if val is None else (val>=thresholds[key] if key in ("spearman","throughput_128") else val<=thresholds[key])
    fresh={}
    for name,row in evaluation["new_events"].items():
        if row["split"]=="test":
            v=row["models"][settings["selected"]]["raw"]
            rt=v["MRT"]
            vals=dict(CSI_NMSE=v["CSI_global"],delta_median=v["delta_NMSE"]["median"],
                      delta_p95=v["delta_NMSE"]["p95"],
                      deployment_relative_loss=1.-rt["deployed"]["mean"]/rt["native"]["mean"])
            fresh[name]=dict(measured=vals,passed=all(x<=thresholds[k] for k,x in vals.items()))
    output_candidates=sorted(set(list(out.glob("*.json"))+list(out.glob("*.svg"))+list((out/"long").glob("*.json"))+
        list((out/"fit").glob("*.json"))+list((out/"native").glob("lane-*/run.json"))))
    tests=(ROOT/"tests/scene_specific_action_evolution_v2").glob("test_*.py")
    sources=[*sorted((ROOT/"scripts/research").glob("ssnaes_v2_*")),*sorted(tests)]
    write_json(target,dict(data=states,quality_reference="V1 frozen 101-frame Raw100K replay, with separately reported fresh-route evaluation.",
        measured=metrics,thresholds=thresholds,gates=flags,fresh_event_gates=fresh,
        accepted=(all(x is True for x in flags.values()) and all(v["passed"] for v in fresh.values())
                  and report.exists() and (out/"timing-branch.json").exists() and (out/"actor-independent.json").exists()),
        selected_variant=settings["selected"],online_RT=0 if loop is not None else None,WAM_developed=False,
        artifacts={str(p.relative_to(out)):digest(p) for p in output_candidates if p!=target},
        source={str(p.relative_to(ROOT)):digest(p) for p in sources},
        lookups={"unmeasured":"null","reference":"Raw100K, separate partial certified subfield, no modification of either."}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    issue(a.out)
