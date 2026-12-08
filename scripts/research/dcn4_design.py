"""Export train-only physical probes for the Actor surface dictionary."""

import argparse
from pathlib import Path

import numpy as np

from dcn2_capture import make_states
from dcn2_mechanics import packet_rows
from dcn4_city import OUT, V3, digest, read, write_json
from pnwo_dynamic_corpus import ASSETS, DynamicScenes


def freeze(out):
    folder = out/"design"
    folder.mkdir(exist_ok=True)
    file = folder/"train-packets.npz"
    if file.exists():
        raise FileExistsError(file)
    keys, metadata, packets = [], [], []
    for root in (V3.parent/"neural_wireless_environment_v2", V3, out):
        plan = read(root/"plan.json")
        scene = DynamicScenes(ASSETS, "full64") if root == out else None
        for group in plan["groups"]:
            if group["fold"] != "train":
                continue
            new_rows = make_states(scene, group)[1] if scene else None
            for arm in ("control", "joint"):
                if new_rows:
                    state = new_rows[arm][0]
                else:
                    origin = root/"native"/f"lane-{group['lane']}"/f"{group['group']}-{arm}-1"
                    state = read(origin/"physical-state.json")
                key = f"{group['group']}-{arm}"
                packets.append(packet_rows([state])[0])
                keys.append(key)
                metadata.append(dict(key=key, site=group["site"], newer=root==out, source=str(root.name)))
    np.savez_compressed(file, keys=np.asarray(keys), packets=np.stack(packets))
    write_json(folder/"train-packets.json", dict(scope="Training poses only. No target CSI/CIR or Actor support used.",
                                               rows=metadata, sha256=digest(file)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    freeze(parser.parse_args().out)
