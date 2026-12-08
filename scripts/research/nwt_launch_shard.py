"""Submit exactly one explicitly allocated shard of the cost-bound frozen plan."""
import argparse
from pathlib import Path

from nwt_corpus import shard
from nwt_native_results import load_json
from wiwo_ma.neural_sim_v3.native import digest
from wiwo_ma.platform.config import ROOT


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","out","arrays","smoke"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--assets",type=Path,default=ROOT/"artifacts/neural_sim_v3/town-assets")
    p.add_argument("--split",choices=("train","validation","test"),required=True)
    for number in ("start","count","max-seconds","disk-mib","allocator-mib"):
        p.add_argument("--"+number,type=int,required=True)
    a=p.parse_args()
    plan=load_json(a.plan)
    admitted=load_json(a.arrays/"run.json")
    scale=plan["scale"]
    if (admitted.get("status")!="completed" or not admitted.get("source_cost_observed") or
            admitted.get("results",{}).get(scale,{}).get("plan_sha256")!=digest(a.plan)):
        p.error("Expected measured array admission bound to the exact plan")
    if not any(
        cell["split"]==a.split and cell["start"]<=a.start and
        a.start+a.count<=cell["start"]+cell["count"] for cell in plan["proposed_shards"]
    ):
        p.error("Requested group interval is outside its planned split shard")
    a.preflight=False
    shard(a)
