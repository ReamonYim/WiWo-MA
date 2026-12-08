"""Read a completed GPU cost receipt and produce matched-scope first-shard estimates."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from nwt_native_results import load_json
from wiwo_ma.neural_sim_v3.native import digest

SHAPES={"reduced":[2,1,4,64],"full64":[40,1,64,64]}


def summarize(cost,plans):
    path=cost/"run.json"
    receipt=load_json(path)
    if receipt["status"]!="completed":
        raise ValueError("GPU cost receipt is incomplete")
    if len(plans)!=2:
        raise ValueError("Provide the reduced and Full64 plans")
    result=dict(status="completed",schema="nwt-measured-shard-admission-1",
                prior_smoke_sha256=receipt["prior_smoke_sha256"],
                source_cost_receipt_sha256=digest(path),source_cost_observed=True,results={})
    estimates={}
    for p in plans:
        plan=load_json(p)
        scale=plan["scale"]
        expected=SHAPES[scale]
        if "cases" in receipt:
            case=receipt["cases"][scale]
            probes=list(case["poses"].values())
            only=[x["warm_CSI_only"] for x in probes]
            complete=[x["complete_export"] for x in probes]
            warm=[x["solve_wall_s"] for x in only]
            with_paths=[x["solve_wall_s"] for x in complete]
            export_bytes=[sum(f["bytes"] for f in x["paths"].values()) for x in complete]
            first=case["scene_initialization_s"]+case["actor_install_s"]
            mech=[x["mechanics_s"] for x in probes]
            alpha="Measured paired two-pose envelope; confirm by first representative shard"
        else:
            case=receipt["results"][scale]
            only=[]
            complete=[case]
            warm=[case["solve_plus_path_export_s"]]
            with_paths=warm
            export_bytes=[sum(f["bytes"] for f in case["path_capture"].values())]
            first=case["initialization_s"]+case["actor_install_s"]
            mech=[case["mechanics_s"]]
            alpha="One path-inclusive pose used for all planned arithmetic; steady state unknown"
        for item in complete+only:
            if item["H_shape"]!=expected:
                raise ValueError(f"Wrong observed scope for {scale}")
        case_plan=dict(plan_sha256=digest(p),observed_scope=alpha,CSI_only_s=warm if only else None,
                       complete_export_s=with_paths,path_bytes=export_bytes,startup_s=first,
                       captured_fraction=plan["path_labeled_states"]/plan["expected_labels"],
                       shards=[])
        table={g["id"]:g for g in plan["groups"]}
        count_bytes=8*math.prod(expected)
        for shard in plan["proposed_shards"]:
            groups=[g for g in table.values() if g["split"]==shard["split"]]
            items=groups[shard["start"]:shard["start"]+shard["count"]]
            n=len(items)*6
            paths=sum(6 if g["capture_policy"]=="all" else 1 for g in items)
            path_s=paths*max(with_paths)
            csi_s=(n-paths)*max(warm)
            case_plan["shards"].append(dict(**shard,outputs=n,path_outputs=paths,
                observed_pose_estimate_s=first+path_s+csi_s+n*max(mech),
                raw_CSI_bytes=n*count_bytes,observed_NPZ_path_bytes=paths*max(export_bytes),
                scope="HDF5 size, group setup and production P95 require measurement"))
        result["results"][scale]=dict(H_shape=expected,plan_sha256=digest(p),measured_source_case=case)
        estimates[scale]=case_plan
    result["cost_and_shards"]=estimates
    result["nominal_spectral_comparison"]={k:dict(CSI_comparison=v["relative_to_depth3_100k"],
        settings=v["rt"],duration_s=v["solve_wall_s"]) for k,v in receipt.get("spectral_probes",{}).items()}
    result["scope_note"]="No operating threshold inferred from one or two cost poses; propagation profile scoped to the exact config."
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost",type=Path,required=True)
    parser.add_argument("--plan",nargs=2,type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    data=summarize(a.cost,a.plan)
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"run.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
    for name,scope in data["cost_and_shards"].items():
        print(name,scope["observed_scope"],"mean observed export s",mean(scope["complete_export_s"]))
