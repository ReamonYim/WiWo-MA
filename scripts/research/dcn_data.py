"""Compile offline scene modes and audit only development/validation native archives."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn_capture import OUT, read, verify
from nwt_native_support import ACTOR_PREFIX, SpecularFaces
from pnwo_cir_capture import STUDY, ARM_NAMES
from pnwo_dynamic_corpus import ASSETS
from wiwo_ma.neural_sim.wave import rotations
from wiwo_ma.neural_sim_v3.native import digest, write_json

METADATA = ("normal", "offset", "material", "active", "moving", "occupied", "kind")


def pose(state, size=None):
    actor = state["actors"]
    if len(actor) > 1:
        raise ValueError("This prototype uses one composable dynamic object")
    return dict(
        tx=np.asarray(state["tx_port_positions"], dtype=np.float64),
        rx=np.asarray(state["rx_port_positions"], dtype=np.float64),
        tx_r=rotations(state["tx_port_orientations_rad"]),
        rx_r=rotations(state["rx_port_orientations_rad"]),
        actor_c=np.array(actor[0]["position_m"] if actor else [0., 0., 0.]),
        actor_r=np.array(actor[0]["rotation_matrix"] if actor else np.eye(3)),
        half=np.asarray(actor[0]["size_m"] if actor else (size if size is not None else [0., 0., 0.])) / 2,
        present=np.array(bool(actor)),
    )


class Planes:
    def __init__(self, config):
        self.catalog = SpecularFaces(config, ASSETS)
        self.by_primitive = {}
        self.geometry = {}

    def key(self, name, primitive):
        raw = (name, primitive)
        if raw not in self.by_primitive:
            moving = name.startswith(ACTOR_PREFIX)
            triangle, laws = self.catalog.triangles(name, np.array([primitive]), self.catalog.local_vehicle)
            x, y, z = triangle[0]
            n = np.cross(y - x, z - x)
            size = np.linalg.norm(n)
            if size <= 1e-12:
                self.by_primitive[raw] = None
                return None
            n /= size
            n *= np.sign(n[np.argmax(np.abs(n))])
            d = np.dot(x, n)
            law = laws[0]
            # Merge coplanar facets without merging non-coplanar reflection modes.
            # Keep the actual plane for readout. The bins are identifiers only.
            key = (
                name if moving else "",
                *np.rint(n * 1e5).astype(int),
                int(np.rint(d * 1e4)),
                *np.rint(law * 1e5).astype(int),
            )
            self.geometry.setdefault(key, (n, d, law, moving))
            self.by_primitive[raw] = key
        return self.by_primitive[raw]


def read_capture(path, state, planes, carrier, *, modes=True):
    with np.load(path / "channel.npz", allow_pickle=False) as f:
        csi, offsets = f["H"][:, 0], f["frequency_offsets_hz"]
    assert csi.shape == (40, 64, 64) and np.isfinite(csi).all()
    scene = pose(state)
    fields = defaultdict(complex)
    delays = defaultdict(float)
    actor_field = np.zeros_like(csi, dtype=np.complex128)
    actor_mask = np.zeros(csi.shape[:2], bool)
    actor_static = np.zeros_like(actor_field)
    dynamic_count = Counter()
    visible = np.zeros((40, 64), bool)
    rejected = 0
    for file in sorted(path.glob("paths-*.npz")):
        with np.load(file, allow_pickle=False) as f:
            names = json.loads(str(f["object_map_json"]))
            user, tx = f["user"], f["tx_port"]
            source, dest = f["source_positions"], f["target_positions"]
            types, objects, primitive = f["interaction_types"], f["object_ids"], f["primitive_ids"]
            native, delay = f["coefficient"], f["delay_s"].astype(float)
        np.testing.assert_array_equal(source, scene["tx"][tx])
        np.testing.assert_array_equal(dest, scene["rx"][user])
        order = np.count_nonzero(types, axis=1)
        visible[user[order == 0], tx[order == 0]] = True
        actor_objects = [int(k) for k, name in names.items() if name.startswith(ACTOR_PREFIX)]
        dynamic = np.isin(objects, actor_objects).any(1)
        for selection, array in ((dynamic, actor_field), (~dynamic, actor_static)):
            rows = np.flatnonzero(selection)
            for start in range(0, len(rows), 4096):
                keys = rows[start:start + 4096]
                values = native[keys, None] * np.exp(-2j * np.pi * delay[keys, None] * offsets)
                np.add.at(array, (user[keys], tx[keys]), values)
        actor_mask[user[dynamic], tx[dynamic]] = True
        dynamic_count.update(map(int, order[dynamic]))
        if not modes:
            continue
        for i, count in enumerate(order):
            if np.any(types[i, :count] != 1):
                raise ValueError("Only the frozen LOS/specular protocol belongs in this corpus")
            signature = tuple(planes.key(names[str(int(a))], int(b)) for a, b in
                              zip(objects[i, :count], primitive[i, :count], strict=True))
            if None in signature:
                rejected += 1
                continue
            key = int(user[i]), int(tx[i]), signature
            # The native tap already carries carrier phase. Demodulate each raw
            # record before summing so recurring solver multiplicity is visible.
            fields[key] += native[i] * np.exp(2j * np.pi * carrier * delay[i])
            delays[key] = delay[i]
    return dict(inputs=scene, H=csi, offsets=offsets, fields=fields, delays=delays,
                los=visible, actor_mask=actor_mask, actor_H=actor_field.astype(np.complex64),
                actor_orders={str(k): v for k, v in sorted(dynamic_count.items())},
                cfr_audit=float(np.sum(abs(actor_field + actor_static - csi)**2) /
                                max(np.sum(abs(csi)**2), 1e-30)), degenerate_records=rejected)


def static_index(out):
    plan = read(out / "plan.json")
    index = {p.parent.name: p.parent for p in (out / "static-native").glob("lane-*/*/receipt.json")}
    for site in plan["sites"]:
        for arm in site["arms"]:
            path = index[f"{site['id']}-{arm['arm']}"]
            row = read(path / "receipt.json")
            verify(path, row, arm["physical_sha256"], digest(out / "plan.json"))
            yield path, read(path / "physical-state.json"), site["split"], site["id"], arm["arm"]


def dynamic_index():
    # These are only the explicit, already-open development pilot lanes from V3.
    # Fit/validation split by event on a shared route, not a new blind-route test.
    for lane, fold in ((0, "train"), (1, "train"), (2, "validation")):
        folder = STUDY / f"native-lane-{lane}"
        run = read(folder / "run.json")
        assert run["group"]["split"] == "development" and run["group"]["route_id"] == "v3-00"
        for arm in ARM_NAMES:
            path = folder / f"{arm}-4"
            receipt = run["captures"][f"{arm}-4"]
            assert digest(path / "channel.npz") == receipt["CSI_sha256"]
            for name, row in receipt["paths"].items():
                assert digest(path / name) == row["sha256"]
            yield path, read(folder / f"physical-{arm}.json"), fold, run["group"]["id"], arm


def atlas(frames, planes, per_panel, bins=8):
    total = defaultdict(Counter)
    for frame in frames:
        for (u, tx, key), value in frame["fields"].items():
            total[u, tx // 4 if per_panel else tx][key] += abs(value)**2
    shape = (40, 16 if per_panel else 64, bins + 1)
    normal = np.zeros((*shape, 3, 3))
    offset = np.zeros((*shape, 3))
    material = np.broadcast_to([1., 0., 0., 0.], (*shape, 3, 4)).copy()
    active = np.zeros((*shape, 3), bool)
    moving = np.zeros_like(active)
    occupied = np.zeros(shape, bool)
    kind = np.zeros(shape, np.int64)
    lookup = {}
    for u in range(shape[0]):
        for tx in range(shape[1]):
            ranks = [key for key, _ in total[u, tx].most_common() if key]
            if sum(1 for key in ranks if any(planes.geometry[k][-1] for k in key)) and bins >= 2:
                # Reserve at least one Actor slot for the dynamic hypothesis.
                dynamic = next(key for key in ranks if any(planes.geometry[k][-1] for k in key))
                ranks = list(dict.fromkeys([*ranks[:bins - 1], dynamic, *ranks]))
            keys = [(), *ranks[:bins]]
            for j, key in enumerate(keys):
                lookup[u, tx, key] = j
                occupied[u, tx, j] = True
                for order, identity in enumerate(key):
                    n, d, law, local = planes.geometry[identity]
                    normal[u, tx, j, order] = n
                    offset[u, tx, j, order] = d
                    material[u, tx, j, order] = law
                    active[u, tx, j, order] = True
                    moving[u, tx, j, order] = local
                kind[u, tx, j] = int(moving[u, tx, j].any()) + int(moving[u, tx, j].any() and len(key) > 1)
    arrays = dict(normal=normal, offset=offset, material=material, active=active,
                  moving=moving, occupied=occupied, kind=kind)
    return arrays, lookup


def pack(out, cohort, bins, groups=None):
    start = perf_counter()
    suffix = f"-g{groups}" if groups is not None else ""
    dest = out / f"{cohort}-pack-{bins}{suffix}"
    if dest.exists():
        raise FileExistsError(dest)
    rows = list(static_index(out) if cohort == "static" else dynamic_index())
    if groups is not None:
        train_sites = sorted({g for _, _, split, g, _ in rows if split == "train"})[:groups]
        rows = [x for x in rows if x[2] != "train" or x[3] in train_sites]
    config = read(rows[0][0] / "native-config.json")
    carrier = config["radio"]["carrier_hz"]
    assert config["radio"]["tx_polarization"] == config["radio"]["rx_polarization"] == "V"
    assert config["radio"]["tx_pattern"] == "tr38901" and config["radio"]["rx_pattern"] == "iso"
    planes = Planes(config)
    train = [read_capture(path, state, planes, carrier)
             for path, state, split, _, _ in rows if split == "train"]
    arrays, lookup = atlas(train, planes, True, bins)
    dest.mkdir(parents=True)
    np.savez_compressed(dest / "atlas.npz", **arrays)
    audit = []
    i = 0
    for path, state, split, group, arm in rows:
        if split == "train":
            frame = train[i]
            i += 1
        else:
            frame = read_capture(path, state, None, carrier, modes=False)
        vals = dict(frame["inputs"], **{k: frame[k] for k in ("H", "offsets", "los", "actor_H", "actor_mask")})
        if split == "train":
            # Absolute complex normalized modal supervision. Reference CSI,
            # validation paths and dynamic path ID do not enter the forward.
            modal = np.zeros((40, 64, bins + 1), np.complex64)
            for (u, tx, key), value in frame["fields"].items():
                j = lookup.get((u, tx // 4, key))
                if j is not None:
                    modal[u, tx, j] += value
            vals["modal"] = modal
        name = f"{group}-{arm}.npz"
        np.savez_compressed(dest / name, **vals)
        audit.append(dict(name=name, group=group, arm=arm, split=split,
                          native_path=str(path), reference_sha256=digest(path / "channel.npz"),
                          packed_sha256=digest(dest / name), cfr_nmse=frame["cfr_audit"],
                          actor_orders=frame["actor_orders"]))
    write_json(dest / "manifest.json", dict(
        schema="dcn-scene-atlas-v1", cohort=cohort, records=audit,
        carrier_hz=carrier, radio=config["radio"], rt=config["rt"], initialization_s=perf_counter()-start,
        atlas_sha256=digest(dest / "atlas.npz"), atlas_bytes=(dest / "atlas.npz").stat().st_size,
        occupied_by_kind={str(x): int(np.count_nonzero((arrays["kind"] == x) & arrays["occupied"]))
                          for x in range(3)}, static_shapes=len(planes.catalog.shapes),
        geometry_planes=len(planes.geometry), bins=bins, output_axes=[40, 64, 64],
    ))
    print(dest, len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("static", "dynamic"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--groups", type=int)
    args = parser.parse_args()
    pack(args.out, args.cohort, args.bins, args.groups)


if __name__ == "__main__":
    main()
