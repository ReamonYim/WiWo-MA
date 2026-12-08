"""Compile bounded reusable Actor face sets from independent training geometry."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn2_device import pose
from dcn4_actor import Reflector
from dcn4_city import OUT, digest, read, source_configuration, write_json


@torch.inference_mode()
def compile_dictionary(out):
    result = out/"actor-dictionary.json"
    if result.exists():
        raise FileExistsError(result)
    root = out/"design"
    manifest = read(root/"train-packets.json")
    packet = root/"train-packets.npz"
    assert digest(packet) == manifest["sha256"]
    d = torch.device("cuda:0")
    cfg = source_configuration()["radio"]
    offsets = (np.arange(cfg["num_subcarriers"])-(cfg["num_subcarriers"]-1)/2)*cfg["subcarrier_spacing_hz"]
    reflect = Reflector(out/"actor-faces.npz", out/"static-bvh.npz", d, cfg["carrier_hz"], offsets)
    folder = root/"solved"
    folder.mkdir(exist_ok=True)
    started = perf_counter()
    selected = {"old": defaultdict(lambda: defaultdict(float)), "expanded": defaultdict(lambda: defaultdict(float))}
    audited = []
    with np.load(packet, allow_pickle=False) as f:
        scan = f["packets"]
        for spec, case in zip(manifest["rows"], scan, strict=True):
            key = spec["key"]
            cache = folder/f"{key}.json"
            if cache.exists():
                row = read(cache)
                assert row["train_input_sha256"] == digest(packet)
                powers = row["energy_by_face"]
            else:
                a = perf_counter()
                found, metrics = reflect.exhaustive(pose(torch.as_tensor(case[None], device=d)))
                powers = defaultdict(float)
                for face, _, _, wave, _ in found.values():
                    powers[str(face)] += float(np.sum(abs(wave)**2, dtype=np.float64))
                row = dict(geometry=metrics, energy_by_face=powers, paths=len(found), 
                           energy=sum(powers.values()), seconds=perf_counter()-a, train_input_sha256=digest(packet))
                write_json(cache, row)
            audited.append(dict(**spec, **{k:v for k,v in row.items() if k!="energy_by_face"}))
            for version in ("old", "expanded"):
                if version == "old" and spec["newer"]:
                    continue
                for face, power in powers.items():
                    selected[version][spec["site"]][int(face)] += power
            print(key, len(powers), row["paths"], round(row["seconds"],3), flush=True)
    banks = {}
    for variant, by_site in selected.items():
        banks[variant] = {site: [i for i, _ in sorted(faces.items(), key=lambda x:(-x[1],x[0]))]
                          for site, faces in by_site.items()}
    write_json(result, dict(faces=banks, training=audited, offline_s=perf_counter()-started,
                            source_sha256=digest(packet), selection="Exact finite geometry on train poses, sorted by coherent-mode energy."))


def subset(spec, stage, site, budget, reflect, device):
    faces = spec["faces"][stage].get(site, [])[:budget]
    ids = torch.as_tensor(faces, dtype=torch.long, device=device)
    plane, inverse = torch.unique(reflect.plane[ids], return_inverse=True)
    return ids, inverse, len(plane)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    compile_dictionary(p.parse_args().out)
