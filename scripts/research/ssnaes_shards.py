"""Reproduce the four frozen Full64 capture assignments."""

import argparse
from pathlib import Path

from dcn4_city import digest, read, write_json
from ssnaes_domain import OUT


def freeze_shards(out):
    plan = out / "scenario-domain.json"
    outputs = {str(n): [] for n in range(4)}
    split_dense = ((54,60), (60,69), (69,101), (0,54))
    for episode in read(plan)["episodes"]:
        identity = episode["id"]
        if identity == "episode-15":
            for lane, (start, stop) in enumerate(split_dense):
                outputs[str(lane)].append(dict(episode=identity,start=start,stop=stop,branches=lane==3))
        else:
            outputs[str(episode["lane"])].append(dict(episode=identity,start=0,stop=episode["count"],branches=False))
    target = out / "capture-shards.json"
    result = dict(domain_sha256=digest(plan),lanes=outputs)
    if target.exists():
        assert read(target) == result
    else:
        write_json(target,result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    freeze_shards(parser.parse_args().out)
