"""Cost from a completed Full64 measurement or explicit dimensional coefficients."""
import argparse
import json
from pathlib import Path
from statistics import median

from nwt_array_diagnostic import scenarios
from nwt_native_results import load_json
from wiwo_ma.neural_sim_v2.town import TownWorld, Vehicle
from wiwo_ma.platform.config import ROOT, estimated_storage
from wiwo_ma.platform.storage import plain


def calculate(assets,arrays):
    cfg=scenarios(assets)["full64"]
    count=estimated_storage(cfg)
    raw_csi=count["users"]*count["rx_ports_max"]*count["tx_ports"]*count["subcarriers"]*8
    world=TownWorld(cfg,Vehicle(assets/"vehicle-receipt.json"))
    states=[world.advance_to(t) for t in (.45,.9,1.35)]
    physical=[len(json.dumps(plain(state),separators=(",",":")).encode()) for state in states]
    cfg_bytes=len(json.dumps(plain(cfg),separators=(",",":")).encode())
    # Input metadata is measured, before HDF5 object/index overhead. Each
    # six-member group shares configuration and the environment descriptor.
    base_meta=median(physical)+cfg_bytes/6
    p=.375
    data_root=arrays/"run.json"
    full=None
    if data_root.is_file():
        received=load_json(data_root)
        if received.get("status")=="completed":
            full=received["results"]["full64"]
            if full["H_shape"]!=[40,1,64,64]:
                raise ValueError("Full64 diagnostic configuration not matched")
    rows=[]
    for n in (500,2000,10000,50000):
        row=dict(n_independent_states=n,native_pairs_if_n_independent_anchors=6*n,
                 uncompressed_csi_gib=n*raw_csi/2**30,
                 representative_raw_metadata_gib=n*base_meta/2**30,
                 path_full_equivalents=n*p,
                 path_gib_per_measured_mib_on_disk=n*p/1024,
                 reserved_card_hours_per_second_of_per_state_time=n/3600,
                 ideal_2card_wall_hours_per_second_of_per_state_time=n/7200,
                 ideal_4card_wall_hours_per_second_of_per_state_time=n/14400)
        if full:
            per=full["mechanics_s"]+full["solve_plus_path_export_s"]
            overhead=full["initialization_s"]+full["actor_install_s"]
            path_bytes=sum(r["bytes"] for r in full["path_capture"].values())
            row.update(native_gpu_hours_observed_pose_envelope=(n*per+overhead)/3600,
                       per_device_startup_s=overhead,
                       ideal_2card_hours=(n*per/2+overhead)/3600,
                       ideal_4card_hours=(n*per/4+overhead)/3600,
                       projected_path_gib=n*p*path_bytes/2**30)
        rows.append(row)
    return dict(status="Native single-pose extrapolation" if full else "Coefficients only; no Full64 timing yet",
                path_fraction_policy=p,selector_rule="Control anchors and all members of 25% visibility-event groups",
                raw_csi_bytes_per_state=raw_csi,observed_state_json_bytes=physical,shared_config_json_bytes=cfg_bytes,
                hdf5_overhead="Unknown until representative native shards; compression not assumed",
                measured_full64=full,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    parent=ROOT/"artifacts/neural_sim_v3"
    p.add_argument("--assets",type=Path,default=parent/"town-assets")
    p.add_argument("--arrays",type=Path,default=parent/"arrays-gpu-formal")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.out.open("x") as f:
        json.dump(calculate(a.assets,a.arrays),f,indent=2,allow_nan=False)
        f.write("\n")
