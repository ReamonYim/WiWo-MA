"""One reduced and one Full64 current-pose experiment using the frozen SDK stack."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import time

import numpy as np

from nwt_native_results import admitted_run, audit_town, complex_errors, load_json
from wiwo_ma.neural_sim_v2.town import TownWorld, Vehicle
from wiwo_ma.neural_sim_v3.native import audit_host, digest, initialize_cuda, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import ROOT, estimated_storage, fingerprint, load, validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.polarized_paths import reconstruct_cfr


def scenarios(assets):
    full = load(assets/"dynamic-config.json")
    reduced = deepcopy(full)
    reduced["base_stations"][0]["panels"] = reduced["base_stations"][0]["panels"][:1]
    reduced["base_stations"][0].pop("hardware_mode",None)
    reduced["users"] = reduced["users"][:2]
    return {"reduced":validate(reduced),"full64":full}


def diagnose(args,folder,assets,cfgs):
    smoke,runtime,_ = admitted_run(args.smoke.resolve(),"smoke",2)
    town = audit_town(args.town.resolve())
    if not town["nominal_witness"]:
        raise ValueError("Town02 nominal native blockage witness must pass first")
    actual = audit_host()
    write_json(folder/"runtime.json",actual)
    for key in ("host","runtime_versions","cuda_visible_devices"):
        if runtime[key]!=actual[key]:
            raise ValueError("Current GPU namespace must match original smoke runtime and GPU selection")
    backend = initialize_cuda(actual)
    start = time.perf_counter()
    disk_limit = args.disk_mib*1024**2
    allocator_limit = args.allocator_mib*1024**2
    run = dict(status="started", schema="nwt-array-diagnostic-1",mitsuba_variant=backend,
               prior_smoke_sha256=digest(args.smoke/"run.json"),town_sha256=digest(args.town/"run.json"),
               source_hashes=smoke["sources"],experiment_sha256=digest(Path(__file__)),
               time_s=args.time,results={},cap=dict(seconds=args.max_seconds,disk_mib=args.disk_mib,
                                                   drjit_allocator_mib=args.allocator_mib))
    engine = None

    def check():
        if time.perf_counter()-start>args.max_seconds:
            raise TimeoutError("Diagnostic CPU+CUDA time budget reached")
        total = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        if total>disk_limit or shutil.disk_usage(folder).free<disk_limit:
            raise RuntimeError("Diagnostic disk budget or reserve exhausted")
        if engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA)>allocator_limit:
            raise RuntimeError("Cumulative Dr.Jit allocator watermark exceeded measured cap")

    write_json(folder/"run.json",run)
    try:
        vehicle = Vehicle(assets/"vehicle-receipt.json")
        materials = part_materials(load_json(assets/"vehicle-receipt.json"),
                                   cfgs["full64"]["radio"]["carrier_hz"],"nominal")
        write_json(folder/"nominal-materials.json",materials)
        for name,config in cfgs.items():
            target=folder/name
            target.mkdir()
            native_cfg=deepcopy(config)
            native_cfg["actors"]=[]
            native_cfg["rt"]["max_display_paths"]=0
            t=time.perf_counter()
            physical=TownWorld(config,vehicle).advance_to(args.time)
            mechanics_s=time.perf_counter()-t
            write_json(target/"config.json",config)
            write_json(target/"native-config.json",native_cfg)
            write_json(target/"physical-state.json",physical)
            engine=NativeRT(native_cfg,check_budget=check)
            t=time.perf_counter()
            install_actor(engine,vehicle,materials)
            actor_install_s=time.perf_counter()-t
            updated=expand_parts(physical,vehicle,engine.actors)
            updated["configuration_sha256"]=fingerprint(native_cfg)
            path_capture={}
            def capture(first, arrays):
                check()
                save_start=time.perf_counter()
                destination=target/f"paths-{first:05d}.npz"
                np.savez_compressed(destination,**arrays)
                path_capture[destination.name]=dict(wall_s=time.perf_counter()-save_start,bytes=destination.stat().st_size,
                     paths=len(arrays["user"]), sha256=digest(destination))
            engine.complete_path_sink=capture
            wall_start=time.perf_counter()
            result=engine.solve(updated)
            solve_plus_export=time.perf_counter()-wall_start
            h=result["H"]
            np.savez_compressed(target/"channel.npz",H=h,rx_valid=result["rx_valid"],
                                frequency_offsets_hz=result["frequency_offsets_hz"])
            h_rebuilt=np.zeros(h.shape,np.complex128)
            for filename in path_capture:
                with np.load(target/filename,allow_pickle=False) as archive:
                    h_rebuilt+=reconstruct_cfr([archive],native_cfg)
            np.testing.assert_allclose(h_rebuilt,h,atol=2e-10,rtol=3e-5)
            case=dict(mechanics_s=mechanics_s,actor_install_s=actor_install_s,solve_plus_path_export_s=solve_plus_export,
                      initialization_s=result["initialization_seconds_separate"],actor_and_rx_update_s=result["geometry_update_seconds"],
                      SDK_trace_and_tx_setup_s=sum(r["SDK_wall_seconds"] for r in result["batches"]),
                      CFR_capture_and_path_write_s=sum(r["CFR_and_capture_wall_seconds"] for r in result["batches"]),
                      drjit_allocator_cumulative_peak_bytes=result["allocator_peak_bytes"],path_capture=path_capture,
                      H_shape=list(h.shape),CSI_bytes=(target/"channel.npz").stat().st_size,
                      CSI_sha256=digest(target/"channel.npz"),CIR_to_CFR=complex_errors(h_rebuilt,h),
                      scope="Original Town02 V/V port count and ray settings; exact dynamic vehicle under nominal model")
            write_json(target/"receipt.json",case)
            run["results"][name]=case
            write_json(folder/"run.json",run)
            check()
            engine.close()
            engine=None
        run["status"]="completed"
    except BaseException as error:
        run.update(status="failed_or_interrupted",error=f"{type(error).__name__}: {error}")
        raise
    finally:
        run.update(elapsed_s=time.perf_counter()-start)
        write_json(folder/"run.json",run)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets",type=Path,default=ROOT/"artifacts/neural_sim_v3/town-assets")
    cli.add_argument("--time",type=float,default=.45)
    cli.add_argument("--plan",action="store_true")
    cli.add_argument("--smoke",type=Path)
    cli.add_argument("--town",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--max-seconds",type=int)
    cli.add_argument("--disk-mib",type=int)
    cli.add_argument("--allocator-mib",type=int)
    args=cli.parse_args()
    assets=args.assets.resolve()
    cfgs=scenarios(assets)
    for name,cfg in cfgs.items():
        expected=estimated_storage(cfg)
        expected.update(diagnostic_time_s=args.time,samples_per_src=cfg["rt"]["samples_per_src"],
                        max_depth=cfg["rt"]["max_depth"], csi_only_uncompressed_bytes_per_state=(
                        expected["users"]*expected["rx_ports_max"]*expected["tx_ports"]*expected["subcarriers"]*8))
        print(name,expected,flush=True)
    if args.plan:
        return
    if not all((args.smoke,args.town,args.out)) or not all(
        v is not None and v>0 for v in (args.max_seconds,args.disk_mib,args.allocator_mib)):
        cli.error("Set the two prior runs, output path and all approved resource limits")
    folder=args.out.resolve()
    if not folder.is_relative_to(ROOT/"artifacts/neural_sim_v3"):
        cli.error("Use a new research artifact directory")
    folder.mkdir(parents=True,exist_ok=False)
    diagnose(args,folder,assets,cfgs)


if __name__=="__main__":
    main()
