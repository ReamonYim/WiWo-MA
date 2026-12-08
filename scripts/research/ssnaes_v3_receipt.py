"""Index actual SS-NAES V3 results and their immutable sources."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from dcn4_city import digest, read, write_json
from ssnaes_capture import verified
from ssnaes_v3_common import OUT, ROOT


def acceptance(out):
    result={}

    def check(metric,value,limit,relation,scoped):
        ok=None if value is None else value<=limit if relation=="at_most" else value>=limit
        result[metric]=dict(value=value,threshold=limit,comparison=relation,passed=ok,scope=scoped)

    freeze=out/"fit/frozen.json"
    if freeze.exists() and (out/"evaluation.json").exists():
        selected=read(freeze)["selected"]
        method="V2-physics" if selected=="physics-v2" else selected
        case=read(out/"evaluation.json")["results"]
        event=[a["methods"][method]["raw"] for a in case.values() if a["kind"]=="event"]
        forks=[a["methods"][method]["Raw100K"]["Spearman"] for a in case.values() if a["kind"]=="fork"]
        deltas=np.concatenate([e["per_step"]["delta"] for e in event])
        check("worst_CSI_NMSE",max(x["CSI_global"] for x in event),.01,"at_most","Four independent Raw100K event windows")
        check("delta_median",float(np.median(deltas)),.05,"at_most","All 56 adjacent ten-millisecond Raw100K transitions")
        check("delta_P95",float(np.quantile(deltas,.95)),.1,"at_most","All 56 adjacent ten-millisecond Raw100K transitions")
        check("MRT_deployment_loss",max(1-x["MRT"]["deployed"]["mean"]/x["MRT"]["native"]["mean"] for x in event),
              .05,"at_most","Worst window, same-state Raw100K deployed MRT")
        check("Spearman",min(forks),.95,"at_least","Both same-start Raw100K branch groups")
    continuous=out/"timing-continuous.json"
    if continuous.exists():
        a=read(continuous)
        by_size={r["size"]:r for r in a["rows"]}
        check("end_to_end_median_ms",1000*by_size[1]["statistics"]["wall_s"]["median"],10.,"at_most","Actual complete 10 ms step")
        check("throughput_128_steps_s",by_size[128]["full_actions_per_second"],265.6,"at_least","Actual independent parallel environments")
        check("observed_online_native_RT",a["online_RT"],0,"at_most","Complete measured sequence")
    propagation=out/"propagation-v2.json"
    if propagation.exists():
        latency=read(propagation)["graph"]["GPU_graph_s"]["median"]*1000
        check("GPU_Full64_median_ms",latency,5.,"at_most","All complex CSI elements and resident propagation")
    long=out/"long/result.json"
    if long.exists():
        z=read(long)
        dt=np.asarray(z["gaps_ticks"])
        delta=np.asarray(z["delta_NMSE"])
        check("dense_long_delta_P95",float(np.quantile(delta[dt==1],.95)),.1,"at_most","Long trajectory: Raw100K ten-millisecond pairs only")
        check("long_MRT_loss",1-float(np.mean(z["deployed_MRT"]))/float(np.mean(z["raw_MRT"])),.05,"at_most","Native checkpoints only")
    required={"worst_CSI_NMSE","delta_median","delta_P95","MRT_deployment_loss","Spearman",
        "end_to_end_median_ms","throughput_128_steps_s","observed_online_native_RT",
        "GPU_Full64_median_ms","dense_long_delta_P95","long_MRT_loss"}
    pass_all=required<=result.keys() and all(r["passed"] for r in result.values())
    return dict(acceptance_passed=pass_all,observations=result,
        reason="Same-target physical and deployment thresholds apply. Independent partial certificates supplement the full Raw100K comparisons.")


def collect(out):
    plan=read(out/"plan.json")
    plans={}
    for r in plan["trajectories"]:
        source=out/"plans"/f"{r['id']}.json"
        assert digest(source)==r["sha256"]
        plans[r["id"]]=r["sha256"],read(source)["frames"]
    long_plan=out/"long/plan.json"
    samples=read(long_plan)["state_hashes"] if long_plan.exists() else {}
    work={}
    for folder in ("native","long"):
        shots=Counter()
        durations=[]
        files=list((out/folder).glob("lane-*/**/receipt.json"))
        for p in files:
            row=read(p)
            if folder=="native":
                trial,frames=plans[p.parent.parent.name]
                tick=int(p.parent.name.split("-")[0])
                physical=frames[tick]["state_sha256"]
            else:
                trial=digest(long_plan)
                physical=samples[str(int(p.parent.name.removeprefix("step-")))]
            verified(p.parent,row,physical,trial)
            shots[str(row.get("budget",100000))]+=1
            durations.append(row["solve_wall_s"])
        work[folder]=dict(count=len(files),by_budget=shots,reported_solver_wall_seconds=sum(durations),
            receipts={str(p.relative_to(out)):digest(p) for p in files},
            lanes={str(p.relative_to(out)):digest(p) for p in (out/folder).glob("lane-*/run.json")})
    events={}
    for p in sorted((out/"closure").glob("*.json")):
        o=read(p)
        assert digest(p.with_suffix(".npz"))==o["arrays_sha256"]
        counts=Counter()
        for row in o["delta"]:
            counts.update({k:v for k,v in row["counts"].items()
                if row["actor_first_same_scope"] or k not in ("actor_birth","actor_death")})
        events[p.stem]=dict(frames=len(o["frames"]),first_order_full_mesh_frames=sum(
            x["full_first"] for x in o["frames"]),event_counts=counts,
            new_independently_discovered_higher_modes=sum(x["independent_higher"]["new"] for x in o["frames"]),
            unresolved_raw_energy=sum(x["unresolved_raw_energy"] for x in o["native_comparison"]),
            paired_coherent_cross_energy=sum(x["coherent_cross"] for x in o["delta"]))
    available={}
    if (out/"fit/frozen.json").exists():
        for name,model in read(out/"fit/frozen.json")["models"].items():
            assert digest(out/"fit"/f"{name}.pt")==model["sha256"]
    expected=("evaluation.json","fit/frozen.json","long/result.json","numeric-v3.json","timing-continuous.json",
              "timing-branch.json","stress-1000.json","stress-10000.json","propagation-v2.json",
              "actor-sparsity-diagnostic.json","operator-timing.json","dynamic-support-audit.json",
              "paired-complete-step.json","resident-breakdown.json","closure-parity.json")
    for name in expected:
        p=out/name
        available[name]=digest(p) if p.exists() else None
    artifacts={}
    for folder in ("","closure","certified","fit","long","plans","logs"):
        for p in (out/folder).glob("*"):
            if p.is_file() and p.name!="study-receipt.json" and p.suffix!=".npz" and not p.name.startswith("."):
                artifacts[str(p.relative_to(out))]=digest(p)
    sources={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/"scripts/research").glob("ssnaes_v3_*"))}
    report=ROOT/"docs/scene_specific_action_evolution_v3/occlusion-recovery-coherent-field-v3.md"
    write_json(out/"study-receipt.json",dict(raw_reference="Fixed Full64 Raw100K and independent partial Certified Field",
        explicitly_unresolved=True,native_complete=work["native"]["by_budget"]==plan["counts_by_budget"],
        planned_capture=plan["counts_by_budget"],work=work,event_decomposition=events,artifacts=artifacts,
        source=sources,stage_artifacts=available,first_order_full_mesh_frames=len(list((out/"all-actor").glob("*/*.json"))),
        independent_higher_groups=len(list((out/"higher").glob("*/completed.json"))),
        acceptance=acceptance(out),report_sha256=digest(report),WAM_development=False))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    collect(p.parse_args().out)
