"""Prepare route-disjoint CIR observations and native supervision without refitting RT."""

from argparse import ArgumentParser
from pathlib import Path
import json

import h5py
import numpy as np

from nwt_group_store import sha_file, table_dict
from pnwo_anchor_data import STUDY as V2, inventory, classify
from pnwo_cir_capture import STUDY, ports
from pnwo_dynamic_corpus import DEFAULT_ROOT, MEMBERS
from wiwo_ma.neural_sim_v3.native import write_json


def read(path):
    return json.loads(path.read_text())


def packet(old, group, n=2):
    selected = ports(n)
    anchor = []
    support = np.zeros((len(MEMBERS), 40, 64), dtype=bool)
    for arm, tag in enumerate(MEMBERS):
        for table in group[tag]["path_tables"].values():
            raw = table_dict(table)
            kind, order = classify(raw)
            actor = kind > 1
            # The native support event includes finite-strength actor terms.
            observed = actor & (abs(raw["coefficient"]) > 1e-10)
            support[arm, raw["user"][observed], raw["tx_port"][observed]] = True
            if arm != 0:
                continue
            keep = (order > 0) & np.isin(raw["tx_port"], selected)
            anchor.append(
                dict(
                    ray_tx=raw["tx_port"][keep].astype(np.int64),
                    ray_rx=raw["user"][keep].astype(np.int64),
                    ray_coef=raw["coefficient"][keep].astype(np.complex64),
                    ray_delay=raw["delay_s"][keep].astype(np.float64),
                    ray_vertex=raw["vertices"][keep, 0].astype(np.float64),
                    ray_kind=kind[keep].astype(np.int64),
                )
            )
    rays = {key: np.concatenate([x[key] for x in anchor]) for key in anchor[0]}
    physical = json.loads(group["control"]["physical_json"].asstr()[()])
    actor = physical["actors"][0]
    keys = (
        "H",
        "tx",
        "rx",
        "offsets",
        "env",
        "scene",
        "query",
        "direct",
        "carrier_factor",
        "delay_s",
        "timestamp",
    )
    return dict(
        **{k: old[k] for k in keys},
        **rays,
        support=support,
        measured=old["H"][0][:, selected].copy(),
        actor_pos=np.asarray(actor["position_m"], float),
        actor_rot=np.asarray(actor["rotation_matrix"], float),
        actor_size=np.asarray(actor["size_m"], float),
        budget=np.array(n),
    )


def build(out):
    _, folds = inventory(DEFAULT_ROOT)
    for split, (source, digest, items) in folds.items():
        if sha_file(source) != digest:
            raise ValueError("Native labels changed")
        folder = out / split
        folder.mkdir(parents=True, exist_ok=False)
        old_dir = V2 / "pack" / split
        old_hashes = read(old_dir / "manifest.json")["paths"]
        files = {}
        with h5py.File(source, "r") as h:
            for item in items:
                group = item["id"]
                v2 = old_dir / f"{group}.npz"
                if sha_file(v2) != old_hashes[group]:
                    raise ValueError("Archived field provenance changed")
                target = folder / f"{group}.npz"
                with np.load(v2, allow_pickle=False) as old:
                    np.savez(target, **packet(old, h[group]))
                files[group] = sha_file(target)
        write_json(
            folder / "manifest.json", dict(paths=files, native=digest, split=split)
        )
        print(split, len(files), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=STUDY / "pack")
    build(p.parse_args().out)
