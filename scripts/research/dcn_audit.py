"""Record archive compatibility, leakage boundary and native endpoint separation."""

from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from dcn_capture import OUT, read
from dcn_data import static_index
from pnwo_cir_capture import STUDY
from pnwo_dynamic_corpus import DEFAULT_ROOT
from wiwo_ma.neural_sim_v3.native import digest, write_json


def hdf_receipt(path):
    groups, axes, configs = 0, set(), []
    counts, routes = Counter(), set()
    with h5py.File(path, "r") as f:
        assert bool(f.attrs["complete"])
        for group in f.values():
            groups += 1
            import json
            configuration = json.loads(group.attrs["config"])
            environment = json.loads(group.attrs["environment"])
            routes.add(environment.get("route_id", "unlabelled"))
            configs.append(configuration)
            for arm in group.values():
                counts["states"] += 1
                counts["CIR_states"] += bool(len(arm.get("path_tables", ())))
                axes.add((arm["H"].shape, arm["H"].dtype.str, arm["frequency_offsets_hz"].shape))
        return dict(groups=groups, **counts, axes=sorted(axes), routes=sorted(routes), bytes=path.stat().st_size,
                    frames_complete=True, plan_sha256=str(f.attrs["plan_sha256"]),
                    radio=configs[0]["radio"], sdk_protocol=configs[0]["rt"],
                    single_radio=all(c["radio"] == configs[0]["radio"] for c in configs),
                    single_sdk_protocol=all(c["rt"] == configs[0]["rt"] for c in configs),
                    scene_paths=sorted({c["scene"]["xml_path"] for c in configs}),
                    BS_origins=sorted({tuple(c["base_stations"][0]["position_m"]) for c in configs}),
                    UE_layout_count=len({tuple(tuple(u["position_m"]) for u in c["users"]) for c in configs}))


def check_separation(out):
    cases = {}
    for folder, s, split, group, arm in static_index(out):
        if split != "validation":
            continue
        with np.load(folder / "channel.npz", allow_pickle=False) as data:
            h = data["H"][:,0]
        if arm == "control":
            baseline = h, s
            continue
        ref, control = baseline
        common = (np.asarray(s["tx_port_positions"]) == control["tx_port_positions"]).all(-1)
        common &= (np.asarray(s["tx_port_orientations_rad"]) == control["tx_port_orientations_rad"]).all(-1)
        assert common.any() and (~common).any()
        change = abs(h-ref)**2
        cases[arm] = dict(unchanged_tx=int(common.sum()),
                          unchanged_port_nmse=float(change[:,common].sum()/max(np.sum(abs(ref[:,common])**2),1e-30)),
                          unchanged_delta_fraction=float(change[:,common].sum()/max(change.sum(),1e-30)),
                          unchanged_max_abs=float(np.max(abs(h[:,common]-ref[:,common]))))
    return cases


def run(out):
    parent=DEFAULT_ROOT.parent
    files = {
        "trusted":"corpus-504/accelerated/physics-study/trusted-wave-operator/frozen-eval.json",
        "trusted_reference":"corpus-504/accelerated/physics-study/pnwo-identity/high-budget-gate.json",
        "dynamic_jones":"dynamic-144/results/cpu-v1/test.json",
        "cst_no":"continuous-operator-v1/cpu-v1/test.json",
        "v2":"physics-anchored-operator-v2/l40-v2-20261204T055216Z-validation.json",
        "v3":"cir-continuous-operator-v3/l40-fit-v3/validation.json",
        "v3_oracle":"cir-continuous-operator-v3/oracles.json",
        "v3_speed":"cir-continuous-operator-v3/live-same-accuracy.json",
        "v4_oracle":"dynamic-propagation-support-v4/oracle.json",
        "v4_support":"dynamic-propagation-support-v4/validation.json",
        "v4_boundary":"dynamic-propagation-support-v4/boundary-certified.json",
        "v4_time":"dynamic-propagation-support-v4/live-deduplicated.json",
    }
    reports = {}
    for key, name in files.items():
        path = parent / name
        if path.exists():
            evidence = read(path)
            reports[key]=dict(source=name, sha256=digest(path), top_keys=list(evidence))
    raw = {}
    for name in ("corpus-504","dynamic-144"):
        raw[name] = {fold:hdf_receipt(parent/name/"merged/full64"/fold/"native.h5")
                     for fold in ("train","validation")}
    v3 = read(STUDY/"plan.json")
    hidden = sorted({g["route_id"] for g in v3["groups"] if g["split"]=="blind"})
    write_json(out/"archive-audit.json",dict(archives=raw, evidence=reports, sealed_v3_routes=hidden,
        existing_labels_reused=["v3-00-pre_entry full64 x4", "v3-00-deep_block full64 x4", "v3-00-recovered full64 x4"],
        separate_native_full64_histories=list(parent.glob("*/**/*.hdf5")),
        endpoint_separation=check_separation(out), observation_scope="Test CSI/CIR and sealed V3 paths were not opened."))


if __name__=="__main__":
    run(OUT)
