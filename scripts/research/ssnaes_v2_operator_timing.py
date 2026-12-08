"""Measure neural increment cost separately from geometric and full-field work."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dcn4_city import write_json
from dcn_cuda_graph import CapturedField
from ssnaes_v2_common import OLD, OUT
from ssnaes_v2_field import load_choice, load_definition, physics
from ssnaes_v2_numeric import timed


@torch.inference_mode()
def run(out):
    target=out/"operator-timing-breakdown.json"
    if target.exists():
        return
    d=torch.device("cuda:0")
    bank=load_definition(out,"v3-00",d)
    learned=load_choice(out,d)
    with np.load(OLD/"dataset/episode-15.npz",allow_pickle=False) as src:
        p=torch.as_tensor(src["packet"][30:31],device=d)
    common=bank.geometry(p)
    report={}
    for name,net in (("physics",None),("selected",learned)):
        def make(ops, network=net):
            y=physics(ops,*bank.radio,fast=True) if network is None else network(ops,*bank.radio,fast=True)
            return y[0]

        def full(pkt,fn=make):
            return fn(bank.geometry(pkt["tx"]))

        graph=CapturedField(full,{"tx":p})
        x=full({"tx":p})
        y=graph.run({"tx":p})
        torch.testing.assert_close(x,y,atol=0.,rtol=0.)
        report[name]=dict(graph_full_ms=timed(lambda:graph.run({"tx":p})),
                         coherent_readout_eager_ms=timed(lambda:make(common)),
                         shape=list(y.shape),graph_parity_max_abs=float(abs(x-y).max()))
    write_json(target,dict(device=torch.cuda.get_device_name(0),
        geometry_eager_ms=timed(lambda:bank.geometry(p)),result=report,
        scope="Identical observed physical packet and 32-slot offline Actor bank. GPU events, no CPU mechanical step or native reference query."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
