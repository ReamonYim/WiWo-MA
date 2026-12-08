"""Prepare exact rigid local triangle supports and nominal per-part materials."""

import argparse
from pathlib import Path

import numpy as np

from dcn4_city import OUT, ROOT, digest, source_configuration, write_json
from nwt_native_support import SpecularFaces
from pnwo_dynamic_corpus import ASSETS


def export(out):
    file = out / "actor-faces.npz"
    if file.exists():
        raise FileExistsError(file)
    catalog = SpecularFaces(source_configuration(), ASSETS)
    values = []
    material = []
    layout = []
    for name, (vertices, faces) in catalog.local_vehicle.items():
        layout.append(dict(object=name, row_start=sum(len(x) for x in values), count=len(faces)))
        values.append(vertices[faces])
        params = catalog.profiles["nominal"][name.removeprefix("nwt_vehicle_")]
        material.append(np.broadcast_to(catalog.vector(params, params["thickness_m"], 0.), (len(faces), 4)))
    triangles, laws = np.concatenate(values), np.concatenate(material)
    raw = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    area = np.linalg.norm(raw, axis=-1)
    norm = raw / np.maximum(area, 1e-30)[:, None]
    norm *= np.sign(norm[np.arange(len(norm)), abs(norm).argmax(axis=1)])[:, None]
    d = (norm*triangles[:, 0]).sum(-1)
    keys = np.rint(np.column_stack((norm*1e7, d*1e7, laws*1e7))).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    np.savez_compressed(file, triangles=triangles, normal=norm, laws=laws, plane=inverse,
                        admissible=area > 1e-12)
    write_json(out/"actor-faces.json", dict(
        sha256=digest(file), layout=layout, faces=len(area), admissible=int((area>1e-12).sum()),
        plane_material_groups=len(np.unique(inverse)),
        original_receipt_sha256=digest(ASSETS/"vehicle-receipt.json"),
        sources=[str(p.relative_to(ROOT)) for p in (ASSETS/"vehicle-receipt.json", ASSETS/"vehicle.npz")],
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    export(p.parse_args().out)
