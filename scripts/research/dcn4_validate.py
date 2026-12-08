"""Verify the sparse CFR readout and endpoint permutation on full Town02 fields."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from dcn4_city import OUT, read, write_json
from dcn4_eval import raw
from dcn4_field import Field
from dcn_cuda_graph import CapturedField
from dcn_fit import summarize, take


def bench(graph, inputs, runs=50):
    for _ in range(4):
        graph.run(inputs)
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t = perf_counter()
        graph.run(inputs)
        torch.cuda.synchronize()
        times.append(perf_counter()-t)
    return summarize(times)


@torch.inference_mode()
def validate(out):
    target = out/"numeric-parity.json"
    if target.exists():
        raise FileExistsError(target)
    d = torch.device("cuda:0")
    r = next(x for x in read(out/"data/manifest.json")["groups"] if x["group"]=="space-14")
    state, _, _ = raw(out, r, d)
    model = Field(out, r["site"], d, False, budget=32)
    a, x = model(state)
    b, y = model(state, fused=True)
    torch.testing.assert_close(x, y, atol=2e-10, rtol=2e-6)
    torch.testing.assert_close(a, b, atol=2e-10, rtol=2e-6)
    perm = torch.randperm(40, generator=torch.Generator().manual_seed(456)).to(d)
    s = dict(state, rx=state["rx"][:, perm], rx_r=state["rx_r"][:, perm])
    permutation, _ = model(s, fused=True)
    torch.testing.assert_close(b[:, perm], permutation, atol=2e-10, rtol=2e-6)
    table = []
    for n in (1, 4):
        pack = take(state, slice(4,4+n))
        graphs = {
            "static": CapturedField(lambda z: sum(model.static.readout(z)), pack),
            "full_dense": CapturedField(lambda z: model(z, fused=False)[0], pack),
            "full_fused": CapturedField(lambda z: model(z, fused=True)[0], pack),
        }
        seconds = {k:bench(g,pack) for k,g in graphs.items()}
        table.append(dict(states=n, seconds=seconds))
    write_json(target, dict(shape=list(a.shape), geometry="same finite specular field, FP64 phase",
        max_complex_difference=float((a-b).abs().max()), max_actor_difference=float((x-y).abs().max()),
        permutation_max_complex_difference=float((b[:, perm]-permutation).abs().max()),
        action_delta_max_complex_difference=float(((a[5:]-a[4:5])-(b[5:]-b[4:5])).abs().max()), clocks=table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    validate(p.parse_args().out)
