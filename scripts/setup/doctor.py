"""Report migration prerequisites without substituting a smaller scene."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]


def probe(command):
    try:
        p=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=60)
        return dict(status=p.returncode,stdout=p.stdout.strip(),stderr=p.stderr.strip())
    except (OSError,subprocess.TimeoutExpired) as e:
        return dict(status=1,error=str(e))


def inspect():
    torch=os.environ.get("WIWO_TORCH_PYTHON")
    native=os.environ.get("WIWO_RT_PYTHON")
    result=dict(git=shutil.which("git"),zstd=shutil.which("zstd"),
        GPU=probe(["nvidia-smi","--query-gpu=index,name,driver_version,memory.total,memory.free","--format=csv,noheader"]),
        rt_python=native,torch_python=torch)
    if native:
        result["native"]=probe([native,"-m","wiwo_ma.platform.cli","doctor"])
        result["Town02"]=probe([native,"-m","wiwo_ma.platform.town02","status","--require"])
    if torch:
        result["torch"]=probe([torch,"-c","import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print((torch.ones(32,32,device='cuda')@torch.ones(32,32,device='cuda'))[0,0].item())"])
    for key, relative in {
        "DC-NWFS V3 weights":"artifacts/neural_wireless_environment_v3/model-mesh/frozen.pt",
        "Static BVH":"artifacts/neural_wireless_environment_v4/static-bvh.npz",
        "Actor local BVH":"artifacts/neural_wireless_environment_v3/actor-bvh.npz",
        "SS-NAES V1 dataset":"artifacts/scene_specific_action_evolution_v1/dataset/manifest.json",
        "SS-NAES V2 freeze":"artifacts/scene_specific_action_evolution_v2/fit/frozen.json",
        "SS-NAES V3 freeze":"artifacts/scene_specific_action_evolution_v3/fit/frozen.json",
        "SS-NAES V3 raw reference":"artifacts/scene_specific_action_evolution_v3/native/lane-0/run.json",
    }.items():
        result.setdefault("resources",{})[key]=dict(path=relative,present=(ROOT/relative).is_file())
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    text=json.dumps(inspect(),indent=2)+"\n"
    if a.output:
        a.output.write_text(text)
    print(text,end="")
