"""Admit immutable native groups and prepare the Full64 train/eval field packs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_data import joined
from dcn2_mechanics import packet_rows
from dcn3_raw import native_first_actor
from dcn4_city import OUT, digest, read, write_json
from dcn_data import read_capture


def build(out):
    root = out/"data"
    root.mkdir(exist_ok=True)
    manifest = root/"manifest.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    start = perf_counter()
    result = []
    for group, rows in joined(out, {"train", "pose", "region"}):
        ordered = group["group"]
        fields = [read_capture(p, state, None, c["radio"]["carrier_hz"], modes=False)
                  for p, state, _, c in rows]
        assert max(x["cfr_audit"] for x in fields)<1e-11
        target = root/f"{ordered}.npz"
        offsets = fields[0]["offsets"]
        first = np.stack([native_first_actor(p, offsets) for p, *_ in rows])
        np.savez_compressed(target, packet=packet_rows([r[1] for r in rows]),
                            first_actor=first, offsets=offsets,
                            **{k: np.stack([x[k] for x in fields]) for k in ("H", "los", "actor_H", "actor_mask")})
        result.append(dict(group=ordered, site=group["site"], fold=group["fold"], filename=target.name,
                           sha256=digest(target), paths=[str(p) for p, *_ in rows],
                           CFR_NMSE_max=max(x["cfr_audit"] for x in fields)))
        print(ordered, group["fold"], flush=True)
    assert len(result)==16
    write_json(manifest, dict(groups=result, plan_sha256=digest(out/"plan.json"),
                              plan=read(out/"plan.json")["study"], wall_s=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    build(parser.parse_args().out)
