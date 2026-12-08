"""Paired CSI-only/path-export cost and reduced-array convergence using frozen NativeRT."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import threading
import time

import numpy as np
from nwt_array_diagnostic import scenarios
from nwt_native_results import admitted_run, audit_town, complex_errors, load_json
from wiwo_ma.neural_sim_v2.town import TownWorld, Vehicle
from wiwo_ma.neural_sim_v3.native import audit_host, digest, initialize_cuda, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import ROOT, fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.polarized_paths import reconstruct_cfr


def profiles():
    return {
        "two_bounces":{"max_depth":2},
        "four_bounces":{"max_depth":4},
        "higher_ray_budget":{"samples_per_src":200_000},
        "alternate_seed":{"seed":43},
        "diffuse_existing_materials":{"diffuse_reflection":True},
        "edge_diffraction":{"diffraction":True,"edge_diffraction":True},
        "transmission":{"refraction":True},
    }


def legal_poses(cfg,vehicle):
    """Return two different actor poses and a fixed-time lawful joint candidate."""
    world=TownWorld(cfg,vehicle)
    before=time.perf_counter()
    state=world.advance_to(.9)
    result=[("moving",state,[],time.perf_counter()-before)]
    before=time.perf_counter()
    bs=cfg["base_stations"][0]
    actions=[constrained_target(cfg,bs["id"],panel["id"],[(-1)**i*.001,0,0],
                                [0,0,(-1)**i*np.deg2rad(.05)])
             for i,panel in enumerate(bs["panels"][:2])]
    world.submit_many(actions)
    state=world.advance_to(1.2)
    result.append(("moving_with_joint_action",state,actions,time.perf_counter()-before))
    return result


class ProcessMemory:
    """NVML via nvidia-smi, a sampled process peak rather than an allocator cap."""
    def __init__(self):
        self.stop=threading.Event()
        self.samples=[]
        self.timeline=[]
        self.thread=threading.Thread(target=self.poll,daemon=True)

    def poll(self):
        pid=os.getpid()
        while not self.stop.is_set():
            try:
                rows=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
                                      "--format=csv,noheader,nounits"],capture_output=True,text=True,
                                     timeout=2,check=True).stdout
                for row in rows.splitlines():
                    p,m=[v.strip() for v in row.split(",")]
                    if int(p)==pid and m.isdigit():
                        self.samples.append(int(m))
                        self.timeline.append((time.perf_counter(),int(m)))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop.wait(.2)


def solve(engine,state,cfg,where,export,check,*,execution=None):
    where.mkdir()
    write_json(where/"native-config.json",cfg)
    files={}
    def sink(first,table):
        check()
        start=time.perf_counter()
        target=where/f"paths-{first:05d}.npz"
        np.savez_compressed(target,**table)
        files[target.name]=dict(bytes=target.stat().st_size,sha256=digest(target),
                rows=len(table["user"]),write_s=time.perf_counter()-start)
    engine.complete_path_sink=sink if export else None
    start=time.perf_counter()
    actual=engine.solve(state) if execution is None else engine.solve(state,execution=execution)
    solved=time.perf_counter()-start
    h=actual["H"]
    target=where/"channel.npz"
    mark=time.perf_counter()
    np.savez_compressed(target,H=h,rx_valid=actual["rx_valid"],frequency_offsets_hz=actual["frequency_offsets_hz"])
    csi_write_s=time.perf_counter()-mark
    error=None
    if export:
        h_check=np.zeros_like(h,dtype=np.complex128)
        for filename in files:
            with np.load(where/filename,allow_pickle=False) as handle:
                h_check+=reconstruct_cfr([handle],cfg)
        np.testing.assert_allclose(h_check,h,rtol=3e-5,atol=2e-10)
        error=complex_errors(h_check,h)
    return dict(solve_wall_s=solved,initialization_s=actual["initialization_seconds_separate"],
                actor_and_RX_update_s=actual["geometry_update_seconds"],
                SDK_trace_and_TX_setup_s=sum(row["SDK_wall_seconds"] for row in actual["batches"]),
                CFR_and_capture_s=sum(row["CFR_and_capture_wall_seconds"] for row in actual["batches"]),
                CSI_compressed_bytes=target.stat().st_size,CSI_raw_bytes=h.nbytes,CSI_sha256=digest(target),
                CSI_write_s=csi_write_s,paths=files,CIR_rebuild=error,
                allocator_watermark_bytes=actual["allocator_peak_bytes"],H_shape=list(h.shape)),h


def run(args,folder):
    prior,runtime,_=admitted_run(args.smoke.resolve(),"smoke",2)
    if not audit_town(args.town.resolve())["nominal_witness"]:
        raise ValueError("Invalid native Town witness")
    gpu=audit_host()
    if any(gpu[k]!=runtime[k] for k in ("host","runtime_versions","cuda_visible_devices")):
        raise ValueError("Run using the GPU selection calibrated by the original smoke")
    write_json(folder/"runtime.json",gpu)
    started=time.perf_counter()
    state=dict(schema="nwt-cost-probe-1",status="started",cases={},spectral_probes={},
                prior_smoke_sha256=digest(args.smoke/"run.json"),source_hashes=prior["sources"],
                caps=dict(wall_s=args.max_seconds,disk_mib=args.disk_mib,drjit_mib=args.allocator_mib))
    write_json(folder/"run.json",state)
    watcher=ProcessMemory()
    engine=None
    def check():
        if time.perf_counter()-started>=args.max_seconds:
            raise TimeoutError("Approved wall cap")
        disk=args.disk_mib*2**20
        if sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())>disk or shutil.disk_usage(folder).free<disk:
            raise RuntimeError("Approved disk cap or reserve reached")
        if engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>args.allocator_mib*2**20:
            raise RuntimeError("Approved Dr.Jit allocator-watermark cap")
    try:
        state["cuda_variant"]=initialize_cuda(gpu)
        vehicle=Vehicle(args.assets/"vehicle-receipt.json")
        configs=scenarios(args.assets)
        materials=part_materials(load_json(args.assets/"vehicle-receipt.json"),2.8e9,"nominal")
        write_json(folder/"nominal-materials.json",materials)
        watcher.thread.start()
        for scale,cfg in configs.items():
            start=time.perf_counter()
            poses=legal_poses(cfg,vehicle)
            mechanics=time.perf_counter()-start
            native=deepcopy(cfg)
            native["actors"]=[]
            native["rt"]["max_display_paths"]=0
            engine=NativeRT(native,check_budget=check)
            begin=time.perf_counter()
            install_actor(engine,vehicle,materials)
            installation=time.perf_counter()-begin
            section=dict(scene_initialization_s=engine.initialization_seconds,actor_install_s=installation,
                         mechanics_prepare_bank_s=mechanics,poses={})
            state["cases"][scale]=section
            for i,(name,physical,actions,ms) in enumerate(poses):
                out=folder/scale/name
                out.mkdir(parents=True)
                write_json(out/"physical-state.json",physical)
                points=expand_parts(physical,vehicle,engine.actors)
                points["configuration_sha256"]=fingerprint(native)
                cold=None
                if i==0:
                    cold,_=solve(engine,points,native,out/"first_trace",False,check)
                only,h=solve(engine,points,native,out/"csi_only",False,check)
                with_paths,mate=solve(engine,points,native,out/"complete_paths",True,check)
                section["poses"][name]=dict(time_s=physical["timestamp"],actions=actions,mechanics_s=ms,
                    warm_CSI_only=only,complete_export=with_paths,cold_trace=cold,
                    matched_CSI_only_vs_path_CSI=complex_errors(h,mate),
                    incremental_complete_path_wall_s=with_paths["solve_wall_s"]-only["solve_wall_s"])
                write_json(folder/"run.json",state)
                if scale=="reduced" and i==1:
                    for tag,settings in profiles().items():
                        check()
                        trial=deepcopy(native)
                        trial["rt"].update(settings)
                        trial=validate(trial)
                        engine.config=trial
                        trial_state=dict(points,configuration_sha256=fingerprint(trial))
                        evidence,contrast=solve(engine,trial_state,trial,out/tag,True,check)
                        evidence.update(relative_to_depth3_100k=complex_errors(contrast,h),rt=trial["rt"])
                        state["spectral_probes"][tag]=evidence
                        write_json(folder/"run.json",state)
                    engine.config=native
            section["warm_CSI_only_median_s"]=median(p["warm_CSI_only"]["solve_wall_s"] for p in section["poses"].values())
            engine.close()
            engine=None
        state["status"]="completed"
    except BaseException as exc:
        state.update(status="failed_or_interrupted",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        watcher.stop.set()
        if watcher.thread.ident is not None:
            watcher.thread.join(3)
        if engine is not None:
            engine.close()
        state.update(job_wall_s=time.perf_counter()-started,
                     process_GPU_peak_sample_MiB=max(watcher.samples,default=None),
                     process_GPU_samples=len(watcher.samples))
        write_json(folder/"run.json",state)


if __name__=="__main__":
    base=ROOT/"artifacts/neural_sim_v3"
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=base/"town-assets")
    parser.add_argument("--smoke",type=Path,required=True)
    parser.add_argument("--town",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    for key in ("--max-seconds","--disk-mib","--allocator-mib"):
        parser.add_argument(key,type=int,required=True)
    a=parser.parse_args()
    if min(a.max_seconds,a.disk_mib,a.allocator_mib)<=0 or not a.out.resolve().is_relative_to(base):
        parser.error("Use approved positive resource caps and a fresh private output folder")
    a.out.mkdir(parents=True,exist_ok=False)
    run(a,a.out)
