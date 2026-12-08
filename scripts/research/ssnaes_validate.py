"""Check exact reset, spectral fusion and identical-terminal history sensitivity."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn2_device import pose
from dcn4_city import digest, read, write_json
from ssnaes_model import run_field, sq
from ssnaes_physics import InitialCIR, OUT, SceneBase
from ssnaes_train import load


@torch.inference_mode()
def verify(out):
    target=out/"operator-parity.json"
    if target.exists():
        raise FileExistsError(target)
    d=torch.device("cuda:0")
    start=perf_counter()
    asset=read(out/"paths/reconvergent.json")
    data=out/"dataset"/f"{asset['episode']}-anchor.npz"
    with np.load(data,allow_pickle=False) as f:
        base=SceneBase(out,d)
        anchored=InitialCIR(f,base.frequency,d)
        optimized=InitialCIR(f,base.frequency,d,fused=True)
        first=torch.as_tensor(f["initial_packet"],device=d)
    npz=out/"paths/reconvergent.npz"
    assert digest(npz)==asset["sha256"]
    with np.load(npz,allow_pickle=False) as f:
        cases=torch.as_tensor(f["packets"],device=d)
    assert torch.equal(cases[0,0],cases[1,0])
    assert torch.equal(cases[0,-1],cases[1,-1])
    test=pose(cases[1,[0,2,32,65,88,121,180]])
    x,l=anchored.query(test)
    y,lo=optimized.query(test)
    torch.testing.assert_close(x,y,atol=5e-9,rtol=3e-5)
    torch.testing.assert_close(l,lo,atol=0,rtol=0)
    true=anchored.H0
    ra=optimized.query(pose(first))[0][0]
    torch.testing.assert_close(ra,true,atol=2e-9,rtol=2e-5)
    freq=torch.as_tensor(base.frequency,device=d)
    a,b,e,h,settings=load(out,12,d)
    models={"v4":b,"absolute":b,"cir":b,"recurrent":b,"experts":e,"hybrid":h}
    predictions={n:[] for n in models}
    for s in cases:
        phys=base.geometry(s,optimized)
        for key,net in models.items():
            family="recurrent" if key=="experts" else key
            calc=run_field(net,a,s,*phys,freq,settings["nominal"],method=family,initial=true)
            predictions[key].append(calc[-1])
    summary={key:dict(max_abs=float(abs(u-v).max()),
                      nmse_to_same_terminal=float(sq(u-v).sum()/sq(u).sum().clamp_min(1e-30)))
             for key,(u,v) in predictions.items()}
    write_json(target,dict(
        fused_vs_unfused_field_max_abs=float(abs(x-y).max()),
        reset_field_error_max_abs=float(abs(ra-true).max()),
        identical_start_and_terminal_packet=True,radio_queries_per_history=cases.shape[1]-1,
        identical_terminal_history_difference=summary,device=torch.cuda.get_device_name(),
        seconds=perf_counter()-start,scope="Exact frozen car and receivers. No target labels in either action history."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    verify(p.parse_args().out)
