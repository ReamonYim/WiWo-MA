"""Crossed visibility/complex-field oracle. Truth is confined to scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dcn2_fit import (Field,data_group,dynamic_metrics,flat_features,geometry,load_atlas)
from dcn_fit import dump,metrics,rate,sha
from dcn_field import compose

ROOT=Path(__file__).resolve().parents[2]


def old_model(path,kind,device):
    assert sha(path)==json.loads((path.parent/"fit.json").read_text())["checkpoint_sha256"]
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        p=torch.load(path,map_location=device,weights_only=True)
    m=Field(kind).to(device)
    m.load_state_dict(p["weights"])
    return m,p["cal"]


@torch.inference_mode()
def run(v2,out):
    dev=torch.device("cuda:0")
    root=v2/"dataset"
    meta=json.loads((root/"manifest.json").read_text())
    first,cs=old_model(v2/"model-visibility/frozen.pt","visibility",dev)
    higher,hs=old_model(v2/"model-composed/frozen.pt","composed",dev)
    results=[]
    for record in meta["groups"]:
        name=record["group"]
        source=out/f"oracle-local-{name}.npz"
        if not source.exists():
            continue
        state,truth,f=data_group(root,record,dev)
        atlas=load_atlas(root,meta,record["site"],10,f,dev)
        scene=geometry(atlas,state)
        k,_,_,box,_,mask=scene
        prior=cs[record["site"]]
        old,old_a,base=first(atlas,state,scene,prior)
        features=flat_features(atlas,state,prior,scene)
        ss=first.static(torch.cat((features[...,:-2],torch.zeros_like(features[...,-2:])), -1))
        static=prior["center"]*(1.+.38*ss[...,0].tanh())*torch.polar(torch.ones_like(ss[...,1]),.30*ss[...,1].tanh())
        static *= atlas.kind==0
        with np.load(source,allow_pickle=False) as saved:
            block,valid,first_ref=(torch.as_tensor(saved[l],device=dev) for l in ("blocked","valid","first"))
        certificate_static=compose(k,static*~block)
        dynamic_truth=truth["actor_H"].clone()
        first_truth=torch.cat((torch.zeros_like(first_ref),first_ref))
        ny=higher.gate(flat_features(atlas,state,hs[record["site"]],scene))[...,1:]
        high=hs[record["site"]]["center"]+hs[record["site"]]["scale"]*torch.view_as_complex(ny.tanh().contiguous())
        learned_high=compose(k,high*(atlas.kind==2)*valid*mask)
        scored={}
        for label,pred,actor in (
            ("A",old,old_a),
            ("B",certificate_static+old_a,old_a),
            ("C",old-old_a+dynamic_truth,dynamic_truth),
            ("D",certificate_static+first_truth,first_truth),
            ("E",old+learned_high,old_a+learned_high),
            ("F",certificate_static+dynamic_truth,dynamic_truth),
        ):
            entries=[dict(group=name,arm=a) for a in ("control","micro","rotation","joint")]
            acc=metrics(pred[4:],{k:v[4:] for k,v in truth.items()},entries,5e-7,actor[4:])
            pair=dynamic_metrics(pred,actor,base,truth)
            scored[label]=dict(m=acc,pair=pair)
        on=(slice(4,None),)
        stat=atlas.occupied & (atlas.kind==0)
        act=atlas.occupied & (atlas.kind>0)
        results.append(dict(group=name,event=record["event"],native_rate=float(rate(truth["H"][4:],truth["H"][4:]).sum(-1).mean()),
                            static_box_overblocked=int((box[on]&~block[on]&stat).sum()),
                            static_box_underblocked=int((~box[on]&block[on]&stat).sum()),
                            actor_ray_invalid=int((~mask[4:].bool()&act).sum()),
                            actor_local_mesh_rejected=int((mask[4:].bool()&~valid[4:]&act).sum()),
                            modes= scored))
    dump(out/"dynamic-oracle.json",dict(
         cases=results,scope="Offline frozen V2 models on historical diagnostic folds.",
         additions=dict(A="None.",B="Actor-local exact mesh blockage of the frozen static paths.",
                        C="Native target complex Actor total field.",
                        D="Actor-local mesh blockage and native target single-bounce Actor field.",
                        E="Actor-local ordered finite-surface support of high-order modes with existing composed coefficients.",
                        F="Actor-local mesh blockage and native target total complex Actor field."),
         limits="Static scene support remains frozen. The E local certificate examines Actor surfaces and local shadow only, with no claim to certify every building facet; raw native multiplicity is preserved."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2",type=Path,default=ROOT/"artifacts/neural_wireless_environment_v2")
    p.add_argument("--out",type=Path,default=ROOT/"artifacts/neural_wireless_environment_v3")
    a=p.parse_args();run(a.v2,a.out)
