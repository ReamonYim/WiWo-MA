"""Independently replay the physical cost poses and verify original CUDA exports."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from nwt_array_diagnostic import scenarios
from nwt_cost_probe import legal_poses, profiles
from nwt_native_results import complex_errors, load_json
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v3.native import digest
from wiwo_ma.platform.config import ROOT, fingerprint, frequency_offsets, validate
from wiwo_ma.platform.polarized_paths import reconstruct_cfr


def verify_frame(folder, receipt, cfg, state, shape):
    saved=load_json(folder/"native-config.json")
    assert saved==cfg and fingerprint(saved)==fingerprint(cfg),str(folder)
    csi=folder/"channel.npz"
    assert digest(csi)==receipt["CSI_sha256"] and csi.stat().st_size==receipt["CSI_compressed_bytes"]
    with np.load(csi,allow_pickle=False) as f:
        h=f["H"]
        assert list(h.shape)==shape==receipt["H_shape"]
        assert h.dtype==np.complex64 and np.isfinite(h).all() and np.any(h)
        assert h.nbytes==receipt["CSI_raw_bytes"]
        np.testing.assert_array_equal(f["frequency_offsets_hz"],frequency_offsets(cfg))
        np.testing.assert_array_equal(f["rx_valid"],np.ones(shape[:2],bool))
    reconstructed=np.zeros_like(h,dtype=np.complex128)
    path_rows=0
    path_raw_bytes=0
    path_npz_bytes=0
    write_s=0
    interactions={}
    actor_rows=0
    actor_static_rows=0
    tx=np.asarray(state["tx_port_positions"],np.float32)
    rx=np.asarray(state["rx_port_positions"],np.float32)
    explained=set()
    assert {p.name for p in folder.glob("paths-*.npz")}==set(receipt["paths"])
    for name,spec in receipt["paths"].items():
        file=folder/name
        assert digest(file)==spec["sha256"] and file.stat().st_size==spec["bytes"]
        first=int(file.stem.split("-")[1])
        explained.add(first)
        with np.load(file,allow_pickle=False) as p:
            assert len(p["tx_port"])==spec["rows"]
            assert np.isfinite(p["coefficient"]).all()
            assert np.isfinite(p["delay_s"]).all() and np.all(p["delay_s"]>=0)
            assert np.all(p["rx_element"]==0) and np.all((p["user"]>=0)&(p["user"]<len(rx)))
            start=p["tx_port"]
            assert np.all((start>=first)&(start<min(first+cfg["rt"]["tx_device_chunk"],len(tx))))
            np.testing.assert_array_equal(p["source_positions"],tx[start])
            np.testing.assert_array_equal(p["target_positions"],rx[p["user"]])
            assert np.isfinite(p["vertices"]).all()
            labels=json.loads(str(p["object_map_json"]))
            active=p["interaction_types"]!=0
            for code in p["interaction_types"][active]:
                interactions[str(int(code))]=interactions.get(str(int(code)),0)+1
            for types,objects in zip(p["interaction_types"],p["object_ids"],strict=True):
                names=[labels[str(int(obj))] for kind,obj in zip(types,objects,strict=True) if kind]
                hits=[name.startswith("nwt_vehicle_") for name in names]
                actor_rows+=any(hits)
                actor_static_rows+=any(hits) and not all(hits)
            reconstructed+=reconstruct_cfr([p],cfg)
            path_raw_bytes+=sum(p[k].nbytes for k in p.files)
        path_rows+=spec["rows"]
        path_npz_bytes+=spec["bytes"]
        write_s+=spec["write_s"]
    comparison=None
    if explained:
        assert explained==set(range(0,len(tx),cfg["rt"]["tx_device_chunk"]))
        np.testing.assert_allclose(reconstructed,h,atol=2e-10,rtol=3e-5)
        comparison=complex_errors(reconstructed,h)
        assert np.isclose(comparison["nmse"],receipt["CIR_rebuild"]["nmse"],rtol=1e-7,atol=1e-20)
    return h,dict(path_rows=path_rows,path_raw_bytes=path_raw_bytes,path_npz_bytes=path_npz_bytes,
                  path_write_s=write_s,actor_rows=actor_rows,actor_static_rows=actor_static_rows,
                  interactions=interactions,reconstruction=comparison,**{k:v for k,v in receipt.items() if k not in ("paths","CIR_rebuild")})


def audit(folder,assets,smoke):
    receipt=load_json(folder/"run.json")
    assert receipt["status"]=="completed" and receipt["schema"]=="nwt-cost-probe-1"
    assert receipt["cuda_variant"]=="cuda_ad_mono_polarized"
    assert receipt["prior_smoke_sha256"]==digest(smoke/"run.json")
    assert receipt["source_hashes"]==load_json(smoke/"run.json")["sources"]
    for name,hashed in receipt["source_hashes"].items():
        assert digest(ROOT/name)==hashed
    vehicle=Vehicle(assets/"vehicle-receipt.json")
    results={}
    spectra={}
    archive=set()
    noise=[]
    for scale,cfg in scenarios(assets).items():
        n=deepcopy(cfg)
        n["actors"]=[]
        n["rt"]["max_display_paths"]=0
        n=validate(n)
        result={}
        shape=[2,1,4,64] if scale=="reduced" else [40,1,64,64]
        for name,state,actions,_ in legal_poses(cfg,vehicle):
            base=folder/scale/name
            physical=load_json(base/"physical-state.json")
            assert fingerprint(cfg)==physical["configuration_sha256"]
            for k in ("positions","rotations","tx_port_positions","rx_port_positions",
                      "tx_port_orientations_rad","rx_port_orientations_rad","tx_port_map","rx_port_map"):
                np.testing.assert_array_equal(physical[k],state[k],err_msg=k)
            assert physical["timestamp"]==state["timestamp"]
            np.testing.assert_array_equal(physical["actors"][0]["vertices"],state["actors"][0]["vertices"])
            measurements=receipt["cases"][scale]["poses"][name]
            assert measurements["actions"]==actions
            if actions:
                assert all(p["completed"] for p in physical["mechanics"])
            expanded={}
            channels={}
            for tag,sub in (("cold_trace","first_trace"),("warm_CSI_only","csi_only"),("complete_export","complete_paths")):
                if measurements[tag]:
                    channels[tag],expanded[tag]=verify_frame(base/sub,measurements[tag],n,physical,shape)
                    archive.add(base/sub/"channel.npz")
            same=complex_errors(channels["complete_export"],channels["warm_CSI_only"])
            assert same["nmse"]<1e-10
            if "cold_trace" in channels:
                cold=complex_errors(channels["cold_trace"],channels["warm_CSI_only"])
                assert cold["nmse"]<1e-10
                expanded["cold_vs_warm"]=cold
            noise.append(same["nmse"])
            expanded.update(mechanics_s=measurements["mechanics_s"],time_s=physical["timestamp"],
                            actions=actions,vehicle_position_m=physical["actors"][0]["position_m"],
                            export_vs_only=same)
            result[name]=expanded
            if scale=="reduced" and name=="moving_with_joint_action":
                for tag,measure in receipt["spectral_probes"].items():
                    trial=deepcopy(n)
                    trial["rt"].update(profiles()[tag])
                    trial=validate(trial)
                    h,metrics=verify_frame(base/tag,measure,trial,physical,shape)
                    archive.add(base/tag/"channel.npz")
                    metrics.update(relative_to_nominal=complex_errors(h,channels["warm_CSI_only"]),settings=trial["rt"])
                    spectra[tag]=metrics
        results[scale]=result
    assert archive==set(folder.rglob("channel.npz"))
    return dict(verified_saved_CSI=len(archive),total_source_bytes=sum(x.stat().st_size for x in folder.rglob("*") if x.is_file()),
                cost_receipt_sha256=digest(folder/"run.json"),runtime_receipt_sha256=digest(folder/"runtime.json"),
                job_wall_s=receipt["job_wall_s"],process_GPU_peak_sample_MiB=receipt["process_GPU_peak_sample_MiB"],
                process_GPU_samples=receipt["process_GPU_samples"],array_warm_repeat_nmse_max=max(noise),
                scope="Paired complete-path and CSI-only agreement at fixed policy; no global convergence certification",
                cases=results,spectral_probes=spectra)


if __name__=="__main__":
    f=ROOT/"artifacts/neural_sim_v3"
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cost",type=Path,default=f/"production-01/cost-gpu-0")
    p.add_argument("--assets",type=Path,default=f/"town-assets")
    p.add_argument("--smoke",type=Path,default=f/"smoke-gpu")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=audit(a.cost,a.assets,a.smoke)
    with a.out.open("x") as file:
        json.dump(out,file,indent=2,allow_nan=False)
        file.write("\n")
