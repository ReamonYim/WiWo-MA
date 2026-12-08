"""Measure LOS loss/recovery without injecting the target support at runtime."""

import argparse
import json
from pathlib import Path

import torch

from dcn2_fit import Field, OUT, data_group, flat_features, geometry, load_atlas
from dcn_fit import dump,sha


def report(p,t):
    tp=int((p&t).sum())
    pp=int(p.sum()); tt=int(t.sum())
    return dict(predicted=pp,reference=tt,true_positive=tp,F1=2*tp/(pp+tt) if pp+tt else None)


@torch.inference_mode()
def run(out):
    root=out/"dataset"
    dev=torch.device("cuda:0")
    meta=json.loads((root/"manifest.json").read_text())
    fields={}
    for method in ("closed","visibility","composed"):
        path=out/f"model-{method}"
        filename=path/"frozen.pt"
        assert sha(filename)==json.loads((path/"fit.json").read_text())["checkpoint_sha256"]
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ck=torch.load(filename,map_location=dev,weights_only=True)
        net=Field(method).to(dev)
        net.load_state_dict(ck["weights"])
        ready=[]
        for row in meta["groups"]:
            if row["fold"] not in ("pose","region"):
                continue
            state,obs,offset=data_group(root,row,dev)
            atlas=load_atlas(root,meta,row["site"],10,offset,dev)
            cal=ck["cal"][row["site"]]
            bundle=geometry(atlas,state)
            g=bundle[1]
            static=(cal["center"][...,0].abs()*g[...,0].abs())>1e-11
            if method=="closed":
                unobstructed=~bundle[3][...,0]
            else:
                activate=net.gate(flat_features(atlas,state,cal,bundle))[...,0]
                unobstructed=(5.-10.*bundle[3].float()+activate)[...,0]>0.
            pred=static&unobstructed
            real=obs["los"]
            ready.append(dict(group=row["group"],fold=row["fold"],event=row["event"],
                los_on=report(pred[4:],real[4:]),
                remove_los_when_actor_present=report(pred[:4]&~pred[4:],real[:4]&~real[4:]),
                native_add_los_when_actor_present=int((~real[:4]&real[4:]).sum()),
                predicted_los_false_positive=int((pred[4:]&~real[4:]).sum())))
        fields[method]=ready
    dump(out/"los-visibility-audit.json",dict(methods=fields,
                 scope="Presence at recovery/validation events and paired removal. Does not relabel unsupported raw native paths."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args();run(a.out)
