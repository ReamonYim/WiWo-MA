"""Measure GPU device observation and reward kernels on actual Full64 outputs."""

import argparse
from pathlib import Path

import torch

from dcn4_city import OUT, read, write_json
from dcn4_eval import raw
from dcn4_field import Field
from dcn4_validate import bench
from dcn_cuda_graph import CapturedField
from dcn_fit import rate, take


@torch.inference_mode()
def measure(out):
    target = out/"gpu-components.json"
    if target.exists():
        raise FileExistsError(target)
    d = torch.device("cuda:0")
    item = next(x for x in read(out/"data/manifest.json")["groups"] if x["group"]=="space-14")
    x, _, _ = raw(out, item, d)
    field = Field(out, item["site"], d, False, budget=32)
    result = []
    for count in (1, 4):
        static = take(x, slice(4, 4+count))
        y, _ = field(static, fused=True)
        data = dict(tx=y)
        observation = CapturedField(lambda a:a["tx"][:, :, :4, ::8].reshape(count, -1), data)
        reward = CapturedField(lambda a:rate(a["tx"],a["tx"]).sum(-1), data)
        result.append(dict(count=count, samples=100,
                           observation_s=bench(observation, data, 100), reward_s=bench(reward, data, 100)))
    write_json(target, dict(measurement=result, scope="On-device components alone, synchronized graph inputs and result clones included."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    measure(p.parse_args().out)
