"""Verify and summarize the completed GPU receipt and both frozen model suites."""
import argparse
import json
from math import ceil, isclose
from pathlib import Path

from nwt_accel_pipeline import atomic_json, digest
from nwt_accelerated import read
from nwt_production import P, RUN_ROOT
from wiwo_ma.neural_sim_v2.train import percentiles


MODELS = ("single","nearest","union","deterministic_8","100k_8","1m_8","direct_100k","direct_1m")


def summarize(rows):
    groups = rows["by_group"]
    actions = [(group,tag,item) for group,block in groups.items() for tag,item in block["actions"].items()]
    summary = dict(states=len(actions),groups=len(groups),worst={})
    for dst,key in (("CSI_nmse","nmse"),("delta_nmse","delta_nmse"),("phase_P95_rad","phase_rad"),
                    ("action_phase_P95_rad","action_phase_rad")):
        values = [(group,tag,row[key].get("p95") if isinstance(row[key],dict) else row[key])
                  for group,tag,row in actions]
        values = [r for r in values if r[2] is not None]
        summary[dst] = percentiles([r[2] for r in values])
        if values:
            g,t,m = max(values,key=lambda row:row[2])
            summary["worst"][dst] = dict(group=g,action=t,value=m)
    summary["native_regret"] = percentiles([group["regret_bits_per_s_Hz"] for group in groups.values()])
    summary["pairwise_preference_by_group"] = percentiles(
        [r["pairwise_preference"]["mean"] for r in groups.values() if r["pairwise_preference"].get("n")])
    summary["top1_within_tolerance_n"] = sum(row["top1_within_tolerance"] for row in groups.values())
    g,worst = max(groups.items(),key=lambda row:row[1]["regret_bits_per_s_Hz"])
    summary["worst"]["regret"] = dict(group=g,regret=worst["regret_bits_per_s_Hz"],selected=worst["selected"],
                                     native_best=worst["native_best"],tolerance=worst["near_tie_bit_s_Hz"])
    return summary


def compare_models(gpu, cpu):
    output = {}
    for method in MODELS:
        g = gpu["models"][method]["by_group"]
        c = cpu["models"][method]["by_group"]
        if g.keys()!=c.keys() or any(g[k]["actions"].keys()!=c[k]["actions"].keys() for k in g):
            raise ValueError("Mismatched evaluation identities")
        delta = dict()
        for key in ("nmse","delta_nmse","phase_rad","action_phase_rad"):
            d = []
            for group in g:
                for tag,ref in g[group]["actions"].items():
                    a,b = ref[key],c[group]["actions"][tag][key]
                    if isinstance(a,dict):
                        a,b = a.get("p95"),b.get("p95")
                    if (a is None)!=(b is None):
                        raise ValueError("CPU and CUDA disagree on metric resolution")
                    if a is not None:
                        d.append(abs(a-b))
            delta[key] = max(d,default=0.)
        output[method] = dict(max_abs_paired_metric_differences=delta,
                identical_native_action_selections=sum(g[k]["selected"]==c[k]["selected"] for k in g),
                identical_native_regrets=sum(g[k]["regret_bits_per_s_Hz"]==c[k]["regret_bits_per_s_Hz"] for k in g),
                identical_reported_supports=sum(g[k]["support"]==c[k]["support"] for k in g),groups=len(g))
    return output


def batch_rows(run, outputs):
    report = {}
    for key,row in outputs["legal_actions"].items():
        count = int(key)
        if read(run/f"legal-{count}.json")!=row or row["distinct_actual_TX_positions"]!=count:
            raise ValueError(f"Invalid legal batch {count}")
        if row["mechanics_s"]["n"]!=count or row["query_s"]["n"]!=count:
            raise ValueError(f"Missing physical branches {count}")
        if not isclose(row["actions_per_s"],count/row["total_s"]):
            raise ValueError(f"Invalid throughput {count}")
        ops = row["tensor_operations"]
        if any(ops[f"{name}_calls"]!=ceil(count/row["action_batch"]) for name in ("score","wave-batch")):
            raise ValueError(f"Unverified cross-state batching {count}")
        device = row["tensor"]
        if device["GPU"]!="NVIDIA L40" or device["device"]!="cuda:0":
            raise ValueError("Expected original L40 telemetry")
        report[key] = dict(wall_s=row["total_s"],throughput_Hz=row["actions_per_s"],
                allocated_bytes=device["peak_allocated_bytes"],reserved_bytes=device["peak_reserved_bytes"],
                mechanics=row["mechanics_s"],query=row["query_s"],components=row["query_components"],
                host_cpu_s=row["host_cpu_s"],worker_cpu_s=row["tensor_cpu_s"],shared_history_s=row["shared_history_s"],
                device_timers_s_per_action={f"{op}_{item}":ops[f"{op}_{item}"]/count
                    for op in ("wave-batch","score") for item in (
                        "h2d_s","compute_s","d2h_s","cuda_sync_wall_s","roundtrip_overhead_s")},
                device_bytes_per_action={f"{op}_{item}":ops[f"{op}_{item}"]/count
                    for op in ("wave-batch","score") for item in ("h2d_bytes","d2h_bytes")})
    return report


def audit(root):
    accelerated = root/"accelerated"
    source = accelerated/"full64-l40-gpu0-finish"
    result,independent,protocol = (read(source/name) for name in ("result.json","independent-test.json","protocol.json"))
    if set(result["legal_actions"])!={"1","8","32","128"} or result["states"]!=18 or protocol["device"]!="cuda:0":
        raise ValueError("Expected the completed 1/8/32/128 Full64 suite")
    if any(result[key]!=value for key,value in independent.items()):
        raise ValueError("Final and intermediate test results disagree")
    if result["checkpoints"]!=protocol["completed_fits"]["checkpoints"]:
        raise ValueError("Final receipt and protocol contain different source fits")
    for row in result["checkpoints"].values():
        if digest(Path(row["path"]))!=row["sha256"]:
            raise ValueError("Finished model weight digest mismatch")
    log = (source/"progress.log").read_text()
    if "Traceback" in log or not log.rstrip().endswith(str(source.resolve()/"result.json")):
        raise ValueError("Log lacks successful terminal record")
    records = [json.loads(line) for line in log.splitlines() if line.startswith('{"stage"')]
    if len([row for row in records if row["stage"]=="native_test_group" and row["states"]==6])!=3:
        raise ValueError("Missing independent native evaluation group")
    cpu = read(accelerated/"full64-l40-weights-cpu-reeval/result.json")
    cpu_latency = read(accelerated/"full64-l40-weights-live-parity-cpu.json")["channel_query_s"]
    reduced = root/"models/reduced/seed-1337-epochs-12"
    old = [read(reduced/f"{w}-test.json")["results"] for w in ("100k","1m")]
    mapping = (("single",0,"single"),("nearest",0,"nearest2"),("union",0,"union"),
               ("deterministic_8",0,"deterministic_8"),("100k_8",0,"proposal_8"),("1m_8",1,"proposal_8"),
               ("direct_100k",0,"direct"),("direct_1m",1,"direct"))
    reduced_models = {name:dict(**summarize(old[i][k]),online_CPU_s=old[i][k]["channel_query_s"])
                      for name,i,k in mapping}
    full_models = {name:dict(**summarize(result["models"][name]),
                             online_CPU_s=cpu_latency[name.removesuffix("_8")])
                   for name in MODELS}
    batches = batch_rows(source,result)
    for key,row in batches.items():
        peer = cpu["legal_actions"][key]
        row["same_weights_CPU_wall_s"] = peer["total_s"]
        row["wall_speedup_CPU_over_CUDA"] = peer["total_s"]/row["wall_s"]
    old_perf = read(accelerated/"full64-cpu-parity/result.json")
    cost = read(P/"full64-verified.json")
    native = [v["warm_CSI_only"]["solve_wall_s"] for v in cost["cases"]["full64"].values()]
    return dict(
        scope="Existing test reports are retrospective. Architecture diagnostics must use train/validation only.",
        sources={name:digest(source/name) for name in ("independent-test.json","result.json","progress.log","protocol.json",
                                                         "legal-1.json","legal-8.json","legal-32.json","legal-128.json")},
        gpu_runtime=result["tensor"],gpu_full_campaign_wall_s=result["total_wall_s"],test_wall_s=result["test_wall_s"],
        checkpoints=result["checkpoints"],CUDA_legal=batches,full64=full_models,reduced=reduced_models,
        CPU_CUDA=compare_models(result,cpu),
        parity_scope="Per paired metric, decision and saved support count. Receipts do not contain complex predictions.",
        perf_scopes=dict(native_CSI_only_reference_s=native,legacy_CPU_query_s=old_perf["original_wall_s"],
                         same_state_optimized_CPU_query_s=old_perf["accelerated"]["total_s"],
                         reduced_CPU_throughput_Hz={k:v["actions_per_s"] for k,v in read(
                             accelerated/"reduced-fixed-cpu-actions/result.json")["legal_actions"].items()}),
        note="CPU per-model latency uses three warm validation poses. CUDA 1M action timing uses a live legal branch.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=RUN_ROOT)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error("Supply a new report file")
    result=audit(args.root)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.out,result)
    print(args.out,flush=True)


if __name__=="__main__":
    main()
