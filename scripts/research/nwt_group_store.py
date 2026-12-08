"""Durable per-control-group publication for the frozen original-RT corpus."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts
from wiwo_ma.platform.config import fingerprint, frequency_offsets
from wiwo_ma.platform.polarized_paths import reconstruct_cfr
from wiwo_ma.platform.storage import plain

SOURCE = "Original Sionna RT 2.2.0 CUDA"
SHAPES = {"reduced":(2,1,4,64),"full64":(40,1,64,64)}


def sha_file(path):
    result=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            result.update(block)
    return result.hexdigest()


def fsync(path):
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def fsync_dir(directory):
    fd=os.open(directory,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def table_dict(table):
    return dict({k:v[()] for k,v in table.items()},**dict(table.attrs))


def validate_h5(path,task):
    """Validate all paired-state data and original raw path reconstruction."""
    scale,item=task["scale"],task["item"]
    with h5py.File(path,"r") as archive:
        if (archive.attrs.get("source")!=SOURCE or archive.attrs.get("plan_sha256")!=task["plan_sha256"]
                or archive.attrs.get("split")!=item["split"] or not archive.attrs.get("complete")
                or set(archive)!={item["id"]}):
            raise ValueError("Group HDF5 root identity does not match frozen task")
        g=archive[item["id"]]
        if not g.attrs.get("complete") or json.loads(g.attrs["environment"])!=item:
            raise ValueError("Group metadata is incomplete or differs from plan")
        if set(g)!=set(item["pair_members"]):
            raise ValueError("Missing or unexpected action/control members")
        cfg=json.loads(g.attrs["config"])
        state_id=fingerprint(cfg)
        if (cfg["radio"]["carrier_hz"]!=2.8e9 or cfg["radio"]["num_subcarriers"]!=64 or
                cfg["radio"]["subcarrier_spacing_hz"]!=30_000 or
                cfg["radio"]["tx_pattern"]!="tr38901" or cfg["radio"]["rx_pattern"]!="iso" or
                any(cfg["radio"][side+"_polarization"]!="V" for side in ("tx","rx"))
                or cfg["rt"]["max_depth"]!=3 or cfg["rt"]["samples_per_src"]!=100_000
                or cfg["rt"]["seed"]!=42 or cfg["rt"]["tx_device_chunk"]!=4
                or not cfg["rt"]["los"] or not cfg["rt"]["specular_reflection"] or
                any(cfg["rt"][k] for k in ("diffuse_reflection","refraction","diffraction",
                                             "edge_diffraction","synthetic_array"))):
            raise ValueError("Admitted RF/solver policy does not match corpus")
        physical={}
        seen_paths=0
        for member in item["pair_members"]:
            node=g[member]
            h=node["H"][:]
            if h.dtype!=np.complex64 or h.shape!=SHAPES[scale] or not np.isfinite(h).all():
                raise ValueError("Bad native CSI dtype, shape or values")
            np.testing.assert_array_equal(node["frequency_offsets_hz"][:],frequency_offsets(cfg))
            np.testing.assert_array_equal(node["rx_valid"][:],np.ones(h.shape[:2],bool))
            state=json.loads(node["physical_json"].asstr()[()])
            physical[member]=state
            if state["configuration_sha256"]!=state_id:
                raise ValueError("Physical state fingerprint mismatch")
            timing=json.loads(node.attrs["timing"])
            if not timing.get("scene_hash"):
                raise ValueError("Native scene provenance missing")
            wants=member=="control" or item["capture_policy"]=="all"
            if wants!=("path_tables" in node):
                raise ValueError("Wrong path-capture policy")
            if wants:
                paths=node["path_tables"]
                tables=[table_dict(paths[tag]) for tag in sorted(paths,key=int)]
                if len(tables)!=int(np.ceil(h.shape[2]/cfg["rt"]["tx_device_chunk"])):
                    raise ValueError("Missing original SDK path chunks")
                for index,p in enumerate(tables):
                    start=index*cfg["rt"]["tx_device_chunk"]
                    tx=p["tx_port"]
                    rx=p["user"]
                    assert np.all((tx>=start)&(tx<min(start+cfg["rt"]["tx_device_chunk"],h.shape[2])))
                    assert np.all((rx>=0)&(rx<h.shape[0])) and np.all(p["rx_element"]==0)
                    if (p["coefficient"].dtype!=np.complex64 or not np.isfinite(p["coefficient"]).all() or
                            not np.isfinite(p["vertices"]).all() or not np.isfinite(p["delay_s"]).all() or
                            np.any(p["delay_s"]<0)):
                        raise ValueError("Invalid original CIR coefficient, vertex or delay")
                    objects=json.loads(p["object_map_json"])
                    active=p["interaction_types"]!=0
                    if any(str(int(obj)) not in objects for obj in np.unique(p["object_ids"][active])):
                        raise ValueError("Unknown interaction object in a native path chunk")
                    np.testing.assert_array_equal(p["source_positions"],np.asarray(state["tx_port_positions"],np.float32)[tx])
                    np.testing.assert_array_equal(p["target_positions"],np.asarray(state["rx_port_positions"],np.float32)[rx])
                np.testing.assert_allclose(reconstruct_cfr(tables,cfg),h,atol=2e-10,rtol=3e-5)
                seen_paths+=1
        ctrl=physical["control"]
        for s in physical.values():
            for key in ("timestamp","rx_port_positions","rx_port_orientations_rad","rx_port_map","actors"):
                if s[key]!=ctrl[key]:
                    raise ValueError(f"Counterfactual context changed {key}")
        assert np.isclose(ctrl["timestamp"],item["tick"]/100,atol=1e-12,rtol=0.)
    return dict(states=len(physical),path_labeled_states=seen_paths)


def verify_published(folder,task,deep=False):
    if not folder.exists():
        return None
    with (folder/"receipt.json").open() as stream:
        proof=json.load(stream)
    h=folder/"native.h5"
    item=task["item"]
    if (proof.get("status")!="committed" or proof.get("scale")!=task["scale"] or
            proof.get("plan_sha256")!=task["plan_sha256"] or proof.get("group")!=item["id"] or
            proof.get("split")!=item["split"] or proof.get("states")!=len(item["pair_members"]) or
            proof.get("bytes")!=h.stat().st_size or proof.get("sha256")!=sha_file(h)):
        raise ValueError(f"Committed group failed immutable readback: {folder}")
    if deep:
        computed=validate_h5(h,task)
        assert computed=={k:proof[k] for k in computed}
    return proof


def write_group(stage,task,cfg,states,engine,vehicle,gpu,budget):
    t0=perf_counter()
    item=task["item"]
    native=deepcopy(cfg)
    native["actors"]=[]
    engine.config=native
    config_id=fingerprint(native)
    h5=stage/"native.h5"
    with h5py.File(h5,"x",track_order=True) as file:
        file.attrs.update(source=SOURCE,split=item["split"],plan_sha256=task["plan_sha256"],complete=False)
        g=file.create_group(item["id"],track_order=True)
        g.attrs["environment"]=json.dumps(item,allow_nan=False)
        g.attrs["config"]=json.dumps(cfg,allow_nan=False)
        g.attrs["complete"]=False
        for member in item["pair_members"]:
            state,commands,mechanics_s=states[member]
            physical=expand_parts(state,vehicle,engine.actors)
            physical["configuration_sha256"]=config_id
            tables=[]
            emit=member=="control" or item["capture_policy"]=="all"
            engine.complete_path_sink=(lambda _,table:tables.append(table)) if emit else None
            response=engine.solve(physical)
            node=g.create_group(member)
            node.create_dataset("H",data=response["H"],compression="lzf")
            for key in ("frequency_offsets_hz","rx_valid"):
                node.create_dataset(key,data=response[key])
            node.create_dataset("physical_json",data=json.dumps(plain(state),allow_nan=False),dtype=h5py.string_dtype())
            node.attrs["commands"]=json.dumps(plain(commands),allow_nan=False)
            node.attrs["timing"]=json.dumps(plain(dict(
                mechanics_s=mechanics_s,solver_s=response["solver_wall_seconds"],update_s=response["geometry_update_seconds"],
                batches=response["batches"],memory_bytes=response["allocator_peak_bytes"],scene_hash=response["scene_hash"])))
            if emit:
                group=node.create_group("path_tables",track_order=True)
                for i,table in enumerate(tables):
                    part=group.create_group(str(i))
                    for key,value in table.items():
                        if value.dtype.kind in ("S","U"):
                            part.attrs[key]=str(value)
                        else:
                            part.create_dataset(key,data=value,compression="lzf" if value.ndim else None)
            budget()
        g.attrs["complete"]=True
        file.attrs["complete"]=True
    proof=validate_h5(h5,task)
    proof.update(status="committed",scale=task["scale"],split=item["split"],group=item["id"],
                 plan_sha256=task["plan_sha256"],device=gpu,sha256=sha_file(h5),
                 bytes=h5.stat().st_size,group_s=perf_counter()-t0)
    write_json(stage/"receipt.json",proof)
    fsync(h5)
    fsync(stage/"receipt.json")
    fsync_dir(stage)
    budget()
    return proof


def merge_fold(root,target,tasks):
    scale=tasks[0]["scale"]
    item=tasks[0]["item"]
    split=item["split"]
    plan=tasks[0]["plan_sha256"]
    groups=root/"groups"/scale/split
    if target.exists():
        with (target/"run.json").open() as stream:
            old=json.load(stream)
        assert (old["status"]=="completed" and old["plan_sha256"]==plan
                and old["groups"]==[t["item"]["id"] for t in tasks]
                and old["merged_h5_sha256"]==sha_file(target/"native.h5"))
        return old
    stage=target.with_name(target.name+f".staged-{os.getpid()}")
    stage.mkdir(parents=True,exist_ok=False)
    proofs=[]
    with h5py.File(stage/"native.h5","x",track_order=True) as merged:
        merged.attrs.update(source=SOURCE,split=split,plan_sha256=plan,complete=False)
        for task in tasks:
            name=task["item"]["id"]
            src=groups/name
            proof=verify_published(src,task,deep=True)
            if proof is None:
                raise ValueError(f"Missing complete group {name}")
            proofs.append(proof)
            with h5py.File(src/"native.h5","r") as separate:
                separate.copy(name,merged)
        merged.attrs["complete"]=True
    result=dict(status="completed",split=split,scale=scale,plan_sha256=plan,groups=[p["group"] for p in proofs],
                n_states=sum(p["states"] for p in proofs),path_labeled_states=sum(p["path_labeled_states"] for p in proofs),
                group_receipts=proofs,merged_h5_sha256=sha_file(stage/"native.h5"))
    write_json(stage/"run.json",result)
    fsync(stage/"native.h5")
    fsync(stage/"run.json")
    fsync_dir(stage)
    stage.rename(target)
    fsync_dir(target.parent)
    return result
