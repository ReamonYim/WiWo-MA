"""Build and query the existing static Town02 triangle BVH without RT."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "artifacts/neural_wireless_environment_v3"
OUT = V3.parent / "neural_wireless_environment_v4"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    state = sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024**2), b""):
            state.update(data)
    return state.hexdigest()


def write_json(path, payload):
    def serial(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, default=serial, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def source_configuration():
    return read(V3 / "native/lane-3/cert-15-control-0/native-config.json")


def compile_city(out):
    from wiwo_ma.neural_sim.geometry import Geometry

    out.mkdir(parents=True, exist_ok=True)
    file = out / "static-bvh.npz"
    if file.exists():
        raise FileExistsError(file)
    started = perf_counter()
    cfg = source_configuration()
    geom = Geometry(cfg)
    tree = geom.visibility
    boxes = np.empty((len(tree.nodes), 6))
    nodes = np.zeros((len(tree.nodes), 4), np.int32)
    edges = np.empty((len(tree.triangles), 9))
    leaf = 0
    cursor = 0

    def flatten(j):
        nonlocal leaf, cursor
        lo, hi, ids, children = tree.nodes[j]
        boxes[j] = np.r_[lo, hi]
        nodes[j, 0] = j + 1
        if ids is not None:
            count = len(ids)
            tri = tree.triangles[ids]
            edges[cursor:cursor + count] = np.concatenate(
                (tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            nodes[j, 2:] = cursor, count
            cursor += count
            leaf = max(leaf, count)
            following = j + 1
        else:
            assert children[0] == j + 1
            assert flatten(children[0]) == children[1]
            following = flatten(children[1])
        nodes[j, 1] = following
        return following

    assert flatten(0) == len(nodes) and cursor == len(tree.triangles)
    np.savez(file, bounds=boxes, node=nodes, edges=edges,
             leaf=np.array(1 << (leaf - 1).bit_length()))
    write_json(out / "static-bvh.json", dict(
        triangles=len(edges), nodes=len(nodes), bytes=file.stat().st_size,
        seconds=perf_counter() - started, sha256=digest(file), scene=cfg["scene"],
        scope="Static open-segment visibility on the original V3 Town02 mesh.",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    compile_city(parser.parse_args().out)
