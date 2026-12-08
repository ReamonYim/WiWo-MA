"""Measure propagation coefficient smoothness on training pairs only."""

import argparse
import json
from pathlib import Path

import torch

from dcn2_fit import OUT, get_rows
from dcn_fit import dump, sq, summarize


@torch.inference_mode()
def run(dataset,output):
    if output.exists():
        raise FileExistsError(output)
    dev=torch.device("cuda:0")
    meta=json.loads((dataset/"manifest.json").read_text())
    _,_,rows=get_rows(dataset,meta,10,dev)
    result=[]
    for row in rows:
        record=row["record"]
        _,gain,L,_,_,_=row["geometry"]
        m=row["modal"]
        unwrapped=m*torch.exp(-2j*torch.pi*meta["carrier_hz"]*L/299792458.)
        for offset in (0,4):
            for arm,k in (("micro",1),("rotation",2),("joint",3)):
                i,j=offset,offset+k
                joint=(m[i].abs()>1e-8)&(m[j].abs()>1e-8)
                births=(m[i].abs()<=1e-8)&(m[j].abs()>1e-8)
                deaths=(m[i].abs()>1e-8)&(m[j].abs()<=1e-8)
                ratio=joint&(gain[i].abs()>1e-8)&(gain[j].abs()>1e-8)
                raw=(unwrapped[i]*unwrapped[j].conj())[joint].angle().abs().rad2deg()
                coeff=(m[i]*m[j].conj())[joint].angle().abs().rad2deg()
                # Transport the CONTROL by only the change in the known gain.
                # Report the resulting field deviation, no target coefficient division.
                a=m[i]*gain[j];b=m[j]*gain[i]
                mismatch=float(sq((a-b)[ratio]).sum()/sq(b[ratio]).sum().clamp_min(1e-30))
                result.append(dict(group=record["group"],arm=arm,actor=bool(offset),
                                   persistent=int(joint.sum()),births=int(births.sum()),deaths=int(deaths.sum()),
                                   raw_phase_degrees=summarize(raw),demodulated_phase_degrees=summarize(coeff),
                                   after_Jones_complex_relative_mismatch=mismatch))
    dump(output,dict(scope="Training only. Each complex coefficient is the aggregate of raw native mode contributions.",
                     cases=result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=OUT/"dataset")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.data,a.out)
