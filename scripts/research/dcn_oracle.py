"""Offline, labeled diagnostics for atlas span, phase and coherent missing field."""

import argparse
from pathlib import Path

import numpy as np

from dcn_data import OUT, Planes, atlas, dynamic_index, read, read_capture, static_index
from wiwo_ma.neural_sim_v3.native import write_json


def energy(x):
    return float(np.sum(x.real*x.real+x.imag*x.imag))


def diagnose(out, cohort):
    dest = out / f"{cohort}-span-oracle.json"
    if dest.exists():
        raise FileExistsError(dest)
    rows = list(static_index(out) if cohort == "static" else dynamic_index())
    config = read(rows[0][0] / "native-config.json")
    fc = config["radio"]["carrier_hz"]
    planes = Planes(config)
    train = [read_capture(path, state, planes, fc)
             for path, state, split, _, _ in rows if split == "train"]
    pack = out / f"{cohort}-pack-8"
    manifest = read(pack / "manifest.json")
    arrays, bank = atlas(train, planes, True, manifest["bins"])
    with np.load(pack / "atlas.npz", allow_pickle=False) as saved:
        for key, x in arrays.items():
            np.testing.assert_array_equal(x, saved[key])
    result = []
    by_group = {}
    for path, phys, fold, group, arm in rows:
        if fold != "validation":
            continue
        data = read_capture(path, phys, planes, fc, modes=False)
        h = data["H"]
        offsets = data["offsets"]
        x, y = data["inputs"]["tx"], data["inputs"]["rx"]
        actor = data["inputs"]
        retained = np.zeros_like(h, dtype=np.complex128)
        transported = np.zeros_like(retained)
        omitted = np.zeros_like(retained)
        cached_lengths = {}
        order_kept = np.zeros(4, int)
        order_total = np.zeros(4, int)
        for f in sorted(path.glob("paths-*.npz")):
            import json
            with np.load(f, allow_pickle=False) as t:
                names = json.loads(str(t["object_map_json"]))
                user, tx = t["user"], t["tx_port"]
                interaction, objects, primitive = t["interaction_types"], t["object_ids"], t["primitive_ids"]
                coeff, delay = t["coefficient"], t["delay_s"].astype(float)
            for j, n in enumerate(np.count_nonzero(interaction, axis=1)):
                u, k = int(user[j]), int(tx[j])
                signature = tuple(planes.key(names[str(int(a))], int(b)) for a,b in
                                  zip(objects[j,:n], primitive[j,:n], strict=True))
                raw = coeff[j] * np.exp(-2j*np.pi*delay[j]*offsets)
                mode = bank.get((u, k//4, signature))
                order_total[n] += 1
                if mode is None:
                    omitted[u,k] += raw
                    continue
                order_kept[n] += 1
                retained[u,k] += raw
                key = u, k, mode
                if key not in cached_lengths:
                    p = x[k].copy()
                    for depth in range(n):
                        s = u, k//4, mode, depth
                        normal = arrays["normal"][s]
                        off = arrays["offset"][s]
                        if arrays["moving"][s]:
                            normal = actor["actor_r"] @ normal
                            off += normal @ actor["actor_c"]
                        p -= 2 * (p@normal-off) * normal
                    cached_lengths[key] = np.linalg.norm(y[u]-p)
                dt = cached_lengths[key]/299792458.-delay[j]
                transported[u,k] += raw * np.exp(-2j*np.pi*dt*(fc+offsets))
        native_power = energy(h)
        result.append(dict(group=group, arm=arm, total=order_total, atlas=order_kept,
                           atlas_oracle_nmse=energy(retained-h)/native_power,
                           exact_length_with_oracle_native_coeff_nmse=energy(transported-h)/native_power,
                           length_only_vs_retained_nmse=energy(transported-retained)/max(energy(retained),1e-30),
                           omitted_energy=energy(omitted), represented_energy=energy(retained),
                           coherent_cross=float(2*np.real(np.vdot(retained,omitted))),
                           native_energy=native_power,
                           cfr_nmse=energy(retained+omitted-h)/native_power))
        by_group.setdefault(group,{})[arm] = (h, retained, transported, omitted)
    pairs = []
    for key, arms in by_group.items():
        for arm, values in arms.items():
            if arm == "control":
                continue
            native, represented, transport, missing = (a-b for a,b in zip(values, arms["control"], strict=True))
            scale = energy(native)
            pairs.append(dict(group=key, arm=arm, delta_energy=scale,
                              native_mode_support_and_coeff_delta_nmse=energy(represented-native)/max(scale,1e-30),
                              analytic_length_with_native_coeff_delta_nmse=energy(transport-native)/max(scale,1e-30),
                              missing_delta_energy=energy(missing),
                              coherent_delta_cross=float(2*np.real(np.vdot(represented, missing)))))
    write_json(dest, dict(scope="Oracle read only validation paths after model fit. Never used for field construction.",
                          atlas=pack.name, states=result, pairs=pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=("static","dynamic"))
    p.add_argument("--out", type=Path, default=OUT)
    a=p.parse_args()
    diagnose(a.out,a.cohort)
