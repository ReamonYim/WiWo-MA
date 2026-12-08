"""Check the static triangle visibility asset against the compiled CPU solver."""

import argparse
from pathlib import Path

import numpy as np

from dcn4_city import OUT, ROOT, read, source_configuration, write_json


def cpu(out):
    from wiwo_ma.neural_sim.geometry import Geometry
    from wiwo_ma.neural_sim_v2.visibility import CompiledVisibility

    p = out/"visibility-probes.npz"
    if p.exists():
        raise FileExistsError(p)
    zone = Geometry(source_configuration())
    tree = CompiledVisibility(zone.visibility, ROOT/"artifacts/neural_sim_v2/libvisibility.so")
    batches = []
    r = np.random.default_rng(42064)
    for trial in read(out/"data/manifest.json")["groups"]:
        if trial["fold"]=="train":
            continue
        with np.load(out/"data"/trial["filename"], allow_pickle=False) as f:
            x = f["packet"]
        choose = r.integers(0, 8, size=1536)
        a = x[choose, :192].reshape(-1, 64, 3)[np.arange(len(choose)),r.integers(0,64,len(choose))]
        b = x[choose, 384:504].reshape(-1, 40, 3)[np.arange(len(choose)),r.integers(0,40,len(choose))]
        a += r.normal(0., .04, size=a.shape)
        b += r.normal(0., .04, size=b.shape)
        batches.append((a,b))
    start, end = [np.concatenate([x[i] for x in batches]) for i in (0,1)]
    blocked = tree.blocked(start,end)
    np.savez_compressed(p, start=start, end=end, blocked=blocked)


def cuda(out):
    import torch
    from dcn3_mesh import Mesh

    p = out/"visibility-parity.json"
    d = torch.device("cuda:0")
    obj = Mesh(out/"static-bvh.npz", d)
    with np.load(out/"visibility-probes.npz", allow_pickle=False) as f:
        a,b = (torch.as_tensor(f[k],device=d) for k in ("start","end"))
        occupied = torch.ones(len(a),dtype=torch.bool,device=d)
        measured = obj.blocked(a,b,occupied).cpu().numpy()
        expected = f["blocked"]
    count = int(np.count_nonzero(measured!=expected))
    write_json(p, dict(probes=len(expected), cpu_blocked=int(expected.sum()), cuda_blocked=int(measured.sum()),
                       mismatch=count, scope="Both include all static Town02 triangles, actual endpoint layouts and jitters.",
                       hardware=torch.cuda.get_device_name()))
    if count:
        raise AssertionError(f"{count} GPU segment classifications differed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("cpu", "cuda"))
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    (cpu if a.backend=="cpu" else cuda)(a.out)
