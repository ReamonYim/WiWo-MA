"""Freeze 16 paired Full64 groups on previous RX boundaries and new Actor geometries."""

import argparse
from pathlib import Path

from dcn2_capture import ATLAS, capture, make_states, physical_hash
from dcn4_city import OUT, digest, read, write_json
from pnwo_cir_capture import STUDY
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from wiwo_ma.neural_sim_v3.vehicle import part_materials
from wiwo_ma.platform.config import fingerprint


# Matching clocks and control poses give receiver-only changes. Matching RX
# offsets at different times and fixed final poses give vehicle-only changes.
EVENTS = (
    (0, "specular_birth", -4, -.044, .029, "train"),
    (1, "pre_exit", 4, .054, -.028, "train"),
    (2, "pre_exit", -1, -.048, .041, "train"),
    (3, "pre_entry", -4, .056, .038, "train"),
    (0, "specular_birth", 4, -.044, .029, "train"),
    (1, "pre_exit", -3, .054, -.028, "train"),
    (2, "pre_exit", -1, -.088, .072, "train"),
    (3, "pre_entry", 5, .056, .038, "train"),
    (0, "recovered", 3, -.069, .049, "train"),
    (1, "specular_birth", 5, .073, -.055, "train"),
    (2, "pre_exit", 3, -.088, .072, "train"),
    (3, "specular_birth", -4, .077, .058, "train"),
    (0, "specular_birth", 2, -.061, .052, "pose"),
    (1, "pre_exit", 2, .111, -.075, "region"),
    (2, "pre_exit", -1, -.113, .094, "region"),
    (3, "pre_entry", 1, .056, .038, "pose"),
)


def freeze(out):
    p = out / "plan.json"
    if p.exists():
        raise FileExistsError(p)
    src = STUDY / "plan.json"
    legacy = {g["id"]: g for g in read(src)["groups"] if g["split"] != "blind"}
    city = DynamicScenes(ASSETS, "full64")
    out.mkdir(parents=True, exist_ok=True)
    groups = []
    for i, (site, name, tick, dx, dy, fold) in enumerate(EVENTS):
        item = dict(legacy[f"v3-{site:02d}-{name}"])
        item["tick"] += tick
        group = dict(group=f"space-{i:02d}", number=site, fold=fold, lane=i % 4, site=f"v3-{site:02d}",
                     item=item, shift_m=[dx, dy], base_mm=0.42+0.37*site,
                     base_yaw=0.021+0.087*site, sense=(-1)**site)
        cfg, states = make_states(city, group)
        group["config_sha256"] = fingerprint(cfg)
        group["states"] = {name: {str(actor): physical_hash(physical if actor else dict(physical, actors=[]))
                                  for actor in (0, 1)} for name, (physical, _) in states.items()}
        groups.append(group)
        print(group["group"], group["fold"], item["tick"], flush=True)
    assert len({state for g in groups for arms in g["states"].values() for state in arms.values()}) == 128
    write_json(out / "materials.json", part_materials(read(ASSETS / "vehicle-receipt.json"),
                                                     city.base["radio"]["carrier_hz"], "nominal"))
    write_json(p, dict(schema=ATLAS, source_sha256=digest(src), source_path=str(src), groups=groups,
                       protocol=city.base["rt"], radio=city.base["radio"], arms=list(states),
                       states=128, study="V4 spatial endpoint ladders", blind_access=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("freeze", "capture"))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--lane", type=int, choices=range(4))
    a = p.parse_args()
    if a.op == "freeze":
        freeze(a.out)
    else:
        if a.lane is None:
            p.error("capture requires --lane")
        capture(a.out, a.lane)
