"""Measure the same held-out layout before and after its training-only atlas."""

import json
import argparse
from pathlib import Path

import torch

from dcn2_fit import geometry,load_atlas
from dcn3_fit import OUT,group_data
from dcn3_mesh import Mesh,modal_mesh
from dcn_field import compose
from dcn_fit import dump,metrics


@torch.inference_mode()
def run(out: Path):
    d=torch.device("cuda:0")
    store=out/"dataset"
    meta=json.loads((store/"manifest.json").read_text())
    row=next(x for x in meta["groups"] if x["group"]=="cert-13")
    site=row["site"]
    s,t,f=group_data(store,row,d)
    atlas=load_atlas(store,meta,site,10,f,d)
    operands=geometry(atlas,s)
    hit,_,_=modal_mesh(atlas,s,operands,Mesh(out/"actor-bvh.npz",d))
    y=compose(operands[0],torch.ones_like(hit)*~hit)
    nodes=[dict(group="cert-13",arm=a) for a in ("control","micro","rotation","joint")]
    results=[dict(calibration_groups=0,score=metrics(y[4:],{k:v[4:] for k,v in t.items()},nodes,5e-7))]
    for nn,count in [(16,1),(22,3)]:
        directory=out/("model-learn" if nn==22 else f"model-learn-{nn}")
        j=json.loads((directory/"evaluation.json").read_text())
        row=next(x for x in j["rows"] if x["group"]=="cert-13")
        actual=[x for x in meta["variants"][str(nn)][site]["groups"]]
        assert len(actual)==count
        results.append(dict(calibration_groups=count,calibration_states=len(actual)*8,
                            trained_group_ids=[x["group"] for x in actual],score=row["estimates"]["on"]))
    dump(out/"layout-adaptation.json",dict(site=site,query="cert-13",reports=results,
                 scope="Identical held-out event and fixed raw native benchmark. Zero group fallback is mesh-visible analytic LOS only."))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
