"""Capture the exact field readout, with independent replay parity."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from dcn_fit import dump, forecast, precision_report, retrieve, summarize, sync, take


class CapturedField:
    """Capture a fixed-shape tensor pipeline after warm-up on a side stream."""

    def __init__(self, call, sample):
        self.inputs = {k:v.clone() for k,v in sample.items()}
        self.device = self.inputs["tx"].device
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(3):
                call(self.inputs)
        torch.cuda.current_stream(self.device).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.output = call(self.inputs)

    def run(self, state):
        for k, v in state.items():
            self.inputs[k].copy_(v)
        self.graph.replay()
        # A later replay overwrites graph-owned output storage.
        return self.output.clone()


@torch.inference_mode()
def evaluate(pack, checkpoint, out, repeats=11):
    if out.exists():
        raise FileExistsError(out)
    device = torch.device("cuda:0")
    torch.empty((), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    atlas, model, state, _, _, _, stored = retrieve(pack, checkpoint, device, ("validation",))
    kind, dynamic, cal = (stored["protocol"]["kind"], stored["dynamic"], stored["cal"])

    def model_call(batch):
        return forecast(atlas, model, batch, cal, kind, dynamic)[0]

    result = {}
    graphs = {}
    for count in (1,8,32,128):
        bank = take(state, torch.arange(count,device=device)%len(state["tx"]))
        bank["tx"][:, :, 0] += torch.linspace(-.003,.003,count,device=device)[:,None]
        tile = min(count,8)
        batches=[take(bank,slice(i,i+tile)) for i in range(0,count,tile)]
        sync(device)
        start=perf_counter()
        if tile not in graphs:
            graphs[tile]=CapturedField(model_call,batches[0])
        graph = graphs[tile]
        sync(device)
        setup=perf_counter()-start
        eager=torch.cat([model_call(chunk) for chunk in batches])
        replay=torch.cat([graph.run(chunk) for chunk in batches])
        err=float((eager-replay).abs().max())
        assert torch.equal(eager,replay)
        sample=dict(compile_s=setup, max_abs=err, full64=list(eager.shape))
        for ident, call in (("eager",model_call),("graph",graph.run)):
            stamps=[]
            for i in range(repeats+3):
                sync(device)
                t=perf_counter()
                output=torch.cat([call(b) for b in batches])
                sync(device)
                if i>=3:
                    stamps.append(perf_counter()-t)
            assert torch.equal(output,eager)
            sample[ident]=summarize(stamps)
        result[str(count)]=sample
    dump(out,dict(results=result,resources=precision_report(device),repeats=repeats, warmups=3,
                  scope="Resident full CSI channels, including runtime state copies into graph buffers and synchronization."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack",type=Path,required=True)
    cli.add_argument("--checkpoint",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    evaluate(a.pack,a.checkpoint,a.out)
