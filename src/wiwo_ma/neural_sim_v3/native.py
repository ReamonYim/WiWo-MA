"""CUDA-only worker using the frozen platform PathSolver and complete path sink."""
from copy import deepcopy
import ctypes
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time

import numpy as np

from wiwo_ma.platform.storage import plain
from wiwo_ma.platform.config import ROOT, fingerprint
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.polarized_paths import audit_public_table, reconstruct_cfr
from wiwo_ma.platform.physics import PhysicalWorld
from wiwo_ma.neural_sim_v2.town import TownWorld, Vehicle
from .protocol import (HIGH_SAMPLES, REFERENCE_SAMPLES, REFERENCE_SEED, SMOKE,
                       WITNESS_TIMES, controlled_config, ma_actions, ma_branch, town_config,
                       town_micro_actions)
from .vehicle import PROFILES, expand_parts, install_actor, part_materials

SCHEMA = "wiwo-nwt-v3-native-1"
LABEL_SOURCE = "Sionna_RT_2.2.0_native_full_per_port"


def write_json(path,data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(plain(data),indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def nmse(a,b):
    return float(np.sum(abs(a-b)**2)/max(np.sum(abs(b)**2),1e-30))


def audit_host():
    info = dict(host=platform.node(), python=os.sys.executable, system=platform.platform(),
                device_nodes=[str(x) for x in sorted(Path("/dev").glob("nvidia*"))],
                indicators={name:bool(shutil.which(name)) for name in
                            ("nvidia-smi","srun","sbatch","qsub","docker","podman","ssh","kubectl")},
                execution_sockets=[name for name in ("/var/run/docker.sock","/run/podman/podman.sock",
                                                      "/run/containerd/containerd.sock")
                                   if Path(name).is_socket()],
                available_llvm=[str(x) for x in Path("/usr/lib/x86_64-linux-gnu").glob("libLLVM*.so*")],
                optix_files=[str(x) for x in Path("/usr/lib/x86_64-linux-gnu").glob("libnvoptix.so*")],
                runtime_versions={p:metadata.version(p) for p in ("sionna-rt","mitsuba","drjit")},
                cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                drjit_libllvm_path=os.getenv("DRJIT_LIBLLVM_PATH"))
    proc = Path("/proc/driver/nvidia")
    info["host_pci_inventory"] = [file.read_text().splitlines()[:2] for file in sorted(proc.glob("gpus/*/information"))]
    if (proc/"version").is_file():
        info["kernel_driver_seen"] = (proc/"version").read_text().splitlines()[0]
    if info["indicators"]["nvidia-smi"]:
        try:
            probe = subprocess.run(["nvidia-smi","-L"],capture_output=True,text=True,timeout=8,check=False)
            info["nvidia_smi"] = dict(returncode=probe.returncode,output=(probe.stdout+probe.stderr).strip())
        except subprocess.TimeoutExpired:
            info["nvidia_smi"] = dict(returncode=None,output="Timed out")
    if not info["device_nodes"]:
        try:
            driver = ctypes.CDLL("libcuda.so.1")
            code = driver.cuInit(0)
            name = ctypes.c_char_p()
            driver.cuGetErrorName(code,ctypes.byref(name))
            info["cuda_driver_check"] = dict(cuInit_result=code,error_name=name.value.decode() if name.value else None)
        except (OSError, AttributeError) as err:
            info["cuda_driver_check"] = dict(error=str(err))
    return info


def initialize_cuda(audit):
    if not any(re.fullmatch(r"/dev/nvidia\d+",node) for node in audit["device_nodes"]):
        raise RuntimeError("No mapped NVIDIA compute device in worker namespace")
    if audit.get("nvidia_smi",{}).get("returncode")!=0:
        raise RuntimeError("nvidia-smi could not access the allocated NVIDIA runtime")
    selected = audit.get("cuda_visible_devices") or ""
    if not re.fullmatch(r"(?:[0-9]+|GPU-[0-9a-fA-F-]+|MIG-[0-9a-fA-F-]+)",selected):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to exactly one device granted for this worker")
    import mitsuba as mi
    mi.set_variant("cuda_ad_mono_polarized")
    import drjit as dr
    import sionna.rt as rt
    if rt.__version__!="2.2.0" or not dr.has_backend(dr.JitBackend.CUDA):
        raise RuntimeError("Pinned Sionna CUDA runtime did not initialize")
    return mi.variant()


class Capture:
    def __init__(self, folder, check_budget):
        self.folder = folder
        self.check_budget = check_budget
        self.records = []

    def solve(self, tag, oracle, state, config, physical=None, physical_config=None, extra=None):
        self.check_budget()
        tables = []
        oracle.complete_path_sink = lambda first, table: tables.append((first,table))
        result = oracle.solve(state)
        if result["label_source"]!=LABEL_SOURCE or not tables:
            raise RuntimeError("Worker did not receive the expected SDK path tables")
        validation = [audit_public_table(a,config) for _,a in tables]
        h = result["H"]
        reconstructed = reconstruct_cfr([a for _,a in tables],config)
        error = nmse(reconstructed,h)
        magnitude_error = float(np.max(abs(reconstructed-h),initial=0.))
        if not np.isfinite(reconstructed).all() or not np.allclose(reconstructed,h,atol=2e-10,rtol=3e-5):
            raise RuntimeError(f"SDK CIR/CFR phase check failed for {tag}: NMSE {error:.3g}")
        directory = self.folder/tag
        directory.mkdir()
        write_json(directory/"config.json",config)
        write_json(directory/"physical-state.json",state if physical is None else physical)
        if physical_config is not None:
            write_json(directory/"physical-config.json",physical_config)
        np.savez_compressed(directory/"channel.npz",H=h,rx_valid=result["rx_valid"],
                            frequency_offsets_hz=result["frequency_offsets_hz"])
        actor_rows = 0
        direct = 0
        for first, table in tables:
            np.savez_compressed(directory/f"paths-{first:05d}.npz",**table)
            objects = json.loads(str(table["object_map_json"]))
            ids = [int(key) for key,name in objects.items() if name.startswith("nwt_vehicle_")]
            actor_rows += int(np.count_nonzero(np.any(np.isin(table["object_ids"],ids)&
                                                       (table["interaction_types"]!=0),axis=1)))
            direct += int(np.count_nonzero(np.all(table["interaction_types"]==0,axis=1)))
        result = {key:value for key,value in result.items()
                  if key not in ("H","rx_valid","paths","frequency_offsets_hz")}
        result.update(tag=tag, CIR_reconstruction_nmse=error, CIR_max_abs_error=magnitude_error,
                      direct_rows=direct, vehicle_rows=actor_rows, tables=validation,
                      file_hashes={p.name:digest(p) for p in sorted(directory.iterdir())},
                      H_shape=list(h.shape), extra=extra or {})
        write_json(directory/"receipt.json",result)
        self.records.append(result)
        write_json(self.folder/"completed-states.json",self.records)
        self.check_budget()
        return result,h


def smoke_run(capture):
    from wiwo_ma.neural_sim.operators import PhysicalOperators
    for case in SMOKE:
        cfg = controlled_config(case,capture.folder)
        oracle = NativeRT(cfg,check_budget=capture.check_budget)
        state = PhysicalWorld(cfg).state()
        evidence,h = capture.solve(case,oracle,state,cfg)
        oracle.close()
        if sum(t["polarized_terms"] for t in evidence["tables"])==0 or not np.any(abs(h)>0):
            raise RuntimeError(f"{case} solved without nonzero native propagation")
        operator = PhysicalOperators(cfg)
        prepared = operator.prepare(state, maximum_order=cfg["rt"]["max_depth"])
        comparison = nmse(prepared.assemble(operator.bases(prepared).sum(1)),h)
        if comparison>1e-5:
            raise RuntimeError(f"{case} controlled analytical validation failed: {comparison:g}")
        evidence["analytical_complex_nmse"] = comparison
        write_json(capture.folder/case/"receipt.json",evidence)
        write_json(capture.folder/"completed-states.json",capture.records)


def ma_run(capture):
    cfg = controlled_config("ma",capture.folder)
    oracle = NativeRT(cfg,check_budget=capture.check_budget)
    commands = ma_actions(cfg)
    for name, actions in commands.items():
        state,mid = ma_branch(cfg,name,actions)
        capture.solve(name,oracle,state,cfg,extra=dict(actions=actions,mid_positions=mid["positions"],
                                                       mid_rotations=mid["rotations"]))
    oracle.close()
    # Identical final physical time and pose. Rebuild each variant so config IDs
    # and the actual native seed and ray budgets remain explicit in the export.
    for label,seed,samples in (("repeat",REFERENCE_SEED,REFERENCE_SAMPLES),
                               ("other_seed",43,REFERENCE_SAMPLES),
                               ("higher_budget",REFERENCE_SEED,HIGH_SAMPLES)):
        cfg["rt"].update(seed=seed,samples_per_src=samples)
        oracle = NativeRT(cfg,check_budget=capture.check_budget)
        for action in ("control","x_plus_0.5mm","yaw_plus_0.05deg"):
            state,_ = ma_branch(cfg,action,commands[action])
            capture.solve(f"{label}__{action}",oracle,state,cfg)
        oracle.close()
    from .analysis import analyze_folder
    write_json(capture.folder/"analysis.json",analyze_folder(capture.folder))


def town_run(capture,asset_folder):
    receipt = json.loads((asset_folder/"vehicle-receipt.json").read_text())
    vehicle = Vehicle(asset_folder/"vehicle-receipt.json")
    cfg = town_config(asset_folder)
    initial = deepcopy(cfg)
    initial["actors"] = []
    world = TownWorld(cfg,vehicle)
    states = [world.advance_to(t) for t in WITNESS_TIMES]
    write_json(capture.folder/"vehicle-recipe.json",dict(
        archive=receipt, profiles={p:part_materials(receipt,cfg["radio"]["carrier_hz"],p) for p in PROFILES}))
    oracle = NativeRT(initial,check_budget=capture.check_budget)
    for i,state in enumerate(states):
        stripped = dict(state,actors=[],configuration_sha256=fingerprint(initial))
        capture.solve(f"no_actor_{i}",oracle,stripped,initial)
    # Swap part BSDFs on the same mesh rather than rebuilding Town02 for each profile.
    materials = part_materials(receipt,cfg["radio"]["carrier_hz"],PROFILES[0])
    install_actor(oracle,vehicle,materials)
    for profile in PROFILES:
        materials = part_materials(receipt,cfg["radio"]["carrier_hz"],profile)
        for obj,material in zip(oracle.actors.values(),materials.values(),strict=True):
            obj.radio_material.relative_permittivity = material["relative_permittivity"]
            obj.radio_material.conductivity = material["conductivity_S_per_m"]
            obj.radio_material.thickness = material["thickness_m"]
        for i,state in enumerate(states):
            modified = expand_parts(state,vehicle,oracle.actors)
            modified["configuration_sha256"] = fingerprint(initial)
            capture.solve(f"{profile}_{i}",oracle,modified,initial,physical=state,physical_config=cfg,
                          extra=dict(profile=profile,time_s=WITNESS_TIMES[i]))
        if profile=="nominal":
            for name,action in town_micro_actions(cfg):
                branch = TownWorld(cfg,vehicle)
                branch.submit_many([action])
                state = branch.advance_to(WITNESS_TIMES[1])
                modified = expand_parts(state,vehicle,oracle.actors)
                modified["configuration_sha256"] = fingerprint(initial)
                capture.solve(f"micro_{name}",oracle,modified,initial,physical=state,physical_config=cfg,
                              extra=dict(profile=profile,action=action,time_s=WITNESS_TIMES[1]))
    oracle.close()
    expected = [True,False,True]
    found = [bool(row["direct_rows"]) for row in capture.records if row["tag"].startswith("nominal_")]
    any_reflection = any(row["vehicle_rows"] for row in capture.records if row["tag"].startswith("nominal_"))
    write_json(capture.folder/"town-witness.json",dict(expected_geometric_LOS=expected,native_LOS=found,
        controls_all_have_LOS=all(row["direct_rows"] for row in capture.records if row["tag"].startswith("no_actor_")),
        native_vehicle_reflection_observed=any_reflection,
        native_nominal_witness_confirmed=found==expected))
