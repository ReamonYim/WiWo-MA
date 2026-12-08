"""Compare raw native Actor rows, V3 admission and exhaustive finite geometry."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dcn2_device import pose
from dcn2_fit import geometry, load_atlas
from dcn3_fit import group_data, read_checkpoint
from dcn3_mesh import modal_mesh, local_roots
from dcn4_actor import Reflector
from dcn4_city import OUT, V3, read, source_configuration, write_json
from dcn4_spatial_audit import native_parts
from dcn_fit import take


ARMS = ("control", "micro", "rotation", "joint")


def power(h):
    return float(np.sum(abs(h)**2, dtype=np.float64))


def native_first(path, catalog, offsets):
    parts = {x["object"]: x for x in catalog}
    shape = (40, 64, len(offsets))
    field = np.zeros(shape, np.complex128)
    rows = []
    for p in sorted(path.glob("paths-*.npz")):
        with np.load(p, allow_pickle=False) as f:
            names = json.loads(str(f["object_map_json"]))
            actor = {int(i): parts[obj] for i, obj in names.items() if obj in parts}
            choose = ((f["interaction_types"]!=0).sum(1)==1) & np.isin(f["object_ids"][:, 0], list(actor))
            coeff = f["coefficient"][choose]
            delay = f["delay_s"][choose]
            geom = f["vertices"][choose, 0]
            face = f["primitive_ids"][choose, 0]
            idx = f["object_ids"][choose, 0]
            u, t = f["user"][choose], f["tx_port"][choose]
            complex_wave = coeff[:, None]*np.exp(-2j*np.pi*delay[:, None]*offsets)
            np.add.at(field, (u, t), complex_wave)
            for q, tx, j, prop, xyz, tau, z in zip(u, t, face, idx, geom, delay, complex_wave, strict=True):
                assert int(j) < actor[int(prop)]["count"]
                rows.append((int(q), int(tx), actor[int(prop)]["row_start"]+int(j), xyz, float(tau), z))
    return rows, field


def pack_frame(s):
    # Same FP64 device decoder and angle convention as the residents.
    x = np.zeros((1, 640))
    cursor = 0
    for key in ("tx_port_positions", "tx_port_orientations_rad", "rx_port_positions", "rx_port_orientations_rad"):
        a = np.asarray(s[key]).ravel()
        x[0, cursor:cursor+len(a)] = a
        cursor += len(a)
    if s["actors"]:
        v, = s["actors"]
        x[0, 624:627] = v["position_m"]
        x[0, 627:636] = np.asarray(v["rotation_matrix"]).ravel()
        x[0, 636:639] = np.asarray(v["size_m"])*.5
        x[0, 639] = 1.
    else:
        x[0, 627:636] = np.eye(3).ravel()
    return x


def candidate_reasons(atlas, x, packet, reflect):
    start, end, points = local_roots(atlas, x, packet[4][0])
    xyz, frac, _ = packet[4]
    active = atlas.active
    stage = atlas.occupied & (atlas.kind > 0)
    valid = stage & (~active | ((frac>1e-8)&(frac<1.-1e-8))).all(-1)
    hit = torch.ones_like(valid)
    first = torch.zeros_like(valid)
    later = torch.zeros_like(valid)
    static = torch.zeros_like(valid)
    prev_local = start
    prev_world = x["tx"][:, None, :, None]
    rotation = x["actor_r"][:, None, None, None]
    center = x["actor_c"][:, None, None, None]
    world_end = x["rx"][:, :, None, None]
    for j, p in enumerate(points):
        mode = active[..., j]
        move = atlas.moving[..., j]
        normal = atlas.normal[..., j, :]
        step = normal*.00012
        hit &= ~move | reflect.self_mesh.blocked(p-step, p+step, valid&move)
        occlusion = reflect.self_mesh.blocked(prev_local, p, valid&mode)
        first |= occlusion if j == 0 else False
        later |= occlusion if j > 0 else False
        world = torch.where(move[..., None], (p[..., None, :] @ rotation.transpose(-2, -1))[..., 0, :]+center,
                            xyz[..., j, :])
        static |= reflect.city.blocked(prev_world, world, valid&mode)
        prev_local = torch.where(mode[..., None], p, prev_local)
        prev_world = torch.where(mode[..., None], world, prev_world)
    later |= reflect.self_mesh.blocked(prev_local, end, valid)
    static |= reflect.city.blocked(prev_world, world_end, valid)
    # These are ordered reasons. Retain overlapping flags as separate totals.
    return dict(candidates=int(stage.sum())*len(x["tx"]), invalid_specular_segment=int((stage&~valid).sum()),
                actor_plane_has_no_local_facet=int((valid&~hit).sum()),
                actor_self_occlusion_first=int((valid&hit&first).sum()),
                actor_self_occlusion_later=int((valid&hit&later).sum()),
                static_leg_occlusion=int((valid&hit&static).sum()),
                accepted_all=int((valid&hit&~first&~later&~static).sum()))


def reconstruct(reflect, raw_catalog, path, x):
    started = perf_counter()
    p = np.asarray(reflect.plane.cpu())
    found, screening = reflect.exhaustive(x)
    offsets = reflect.offsets.cpu().numpy()
    rows, native = native_first(path, raw_catalog, offsets)
    independent = np.zeros_like(native)
    for (u, t, _), value in found.items():
        independent[u, t] += value[3]
    matched, unverified = np.zeros_like(native), np.zeros_like(native)
    matched_keys = set()
    row_yes, row_no = 0, 0
    distances = []
    for u, t, j, xyz, tau, wave in rows:
        key = (u, t, int(p[j]))
        result = found.get(key)
        # Keep different overlapping/same primitive native complex rows.
        _, point, length, _, _ = result if result else (None, None, 0., None, None)
        close = result is not None and np.linalg.norm(xyz-point)<.001 and abs(tau*299792458.-length)<.001
        if close:
            row_yes += 1
            matched_keys.add(key)
            distances.append(float(np.linalg.norm(xyz-point)))
            matched[u, t] += wave
        else:
            row_no += 1
            unverified[u, t] += wave
    first_raw_power = sum(power(h[-1]) for h in rows)
    matched_incoherent = sum(power(h[-1]) for h in rows if (h[0], h[1], int(p[h[2]])) in matched_keys)
    labels, _ = native_parts(path, offsets)
    return dict(screening=screening, counts=dict(certified=len(found), sdk=len(rows), sdk_matched=row_yes,
                sdk_unresolved=row_no, certified_without_matching_sdk=len(found)-len(matched_keys)),
                absolute_power=dict(native_first=power(native), native_total_actor=power(labels[-1]),
                    native_matched=power(matched), native_unresolved=power(unverified), independent_first=power(independent),
                    coherent_native_interaction=2*float(np.vdot(matched, unverified).real),
                    all_native_incoherent=first_raw_power, native_incoherent_certified_plane=matched_incoherent),
                independent_vs_raw_first_nmse=power(independent-native)/max(power(native), 1e-30),
                native_first_on_other_native_actor_nmse=power(independent-labels[-1])/max(power(labels[-1]), 1e-30),
                match_vertex_max_m=max(distances, default=None), seconds=perf_counter()-started), found, independent


@torch.inference_mode()
def run(out):
    folder = out/"actor-audit"
    folder.mkdir(exist_ok=True)
    d = torch.device("cuda:0")
    ds = V3/"dataset"
    radio = source_configuration()["radio"]
    offsets = (np.arange(64, dtype=float)-31.5)*radio["subcarrier_spacing_hz"]
    reflect = Reflector(out/"actor-faces.npz", out/"static-bvh.npz", d, radio["carrier_hz"], offsets)
    catalog = read(out/"actor-faces.json")["layout"]
    _, ck = read_checkpoint(V3/"model-learn", ds, d)
    m = read(ds/"manifest.json")
    results = {}
    for g in read(V3/"plan.json")["groups"]:
        name = g["group"]
        if g["fold"] not in ("pose", "region"):
            continue
        output = folder/f"{name}.json"
        if output.exists():
            results[name] = read(output)
            continue
        r = next(z for z in m["groups"] if z["group"]==name)
        x, _, _ = group_data(ds, r, d)
        x = take(x, slice(4, None))
        atlas = load_atlas(ds, m, g["site"], 22, offsets, d)
        packet = geometry(atlas, x)
        cert = modal_mesh(atlas, x, packet, reflect.self_mesh)
        stage = atlas.occupied & (atlas.kind > 0)
        baseline = (atlas.kind==1) & cert[1]
        empty = ((ck["calibration"][g["site"]]["center"].abs()<1e-10)&baseline).sum()
        summary = candidate_reasons(atlas, x, packet, reflect)
        summary["v3_local_only_admitted"] = int((stage&cert[1]).sum())
        summary["first_actor_closed_zero_coeff"] = int(empty)
        fields, summaries = [], []
        for i, arm in enumerate(ARMS):
            path = V3/"native"/f"lane-{g['lane']}"/f"{name}-{arm}-1"
            stats, _, h = reconstruct(reflect, catalog, path, take(x, slice(i, i+1)))
            fields.append(h)
            summaries.append(dict(arm=arm, **stats))
            print(name, arm, stats["counts"], flush=True)
        np.savez_compressed(folder/f"{name}.npz", first=np.stack(fields))
        results[name] = dict(prior_rejection=summary, exhaustively_certified=summaries)
        write_json(output, results[name])
    write_json(out/"actor-rejection.json", dict(
        groups=results, static_and_self_visibility="Independent all triangles, both legs, FP64",
        native_comparison="1 mm world point and delay agreement after matching exact rigid plane family. Unmatched native records retained.",
    ))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    run(p.parse_args().out)
