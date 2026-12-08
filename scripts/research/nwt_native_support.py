"""Independently reconstruct native LOS and specular supports in the frozen Town02 corpus."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import trimesh

from nwt_accel_physics import aggregate, intersections, wave_cpu
from nwt_accel_pipeline import atomic_json, digest
from nwt_group_store import table_dict
from nwt_native_results import complex_errors, evaluate_actions
from nwt_production import BASE, RUN_ROOT, read_schedule
from wiwo_ma.neural_sim.wave import rotations
from wiwo_ma.neural_sim_v2.town import CAR, Vehicle
from wiwo_ma.neural_sim_v2.train import percentiles
from wiwo_ma.neural_sim_v3.vehicle import part_materials
from wiwo_ma.platform.config import ROOT
from wiwo_ma.platform.itu_catalog import load_catalog, material_parameters

ACTOR_PREFIX = "nwt_vehicle_"
CLASSES = ("los", "static_single", "static_multi", "vehicle_only", "vehicle_static")
MODES = ("recorded_points", "solved_finite", "solved_finite_no_vehicle", "solved_finite_unique_support")


def power(h):
    return float(np.sum(abs(h)**2, dtype=np.float64))


class SpecularFaces:
    """Resolve primitive IDs through the XML and local car asset."""

    def __init__(self, cfg, assets):
        self.carrier = cfg["radio"]["carrier_hz"]
        self.xml = ROOT/cfg["scene"]["xml_path"]
        root = ET.parse(self.xml).getroot()
        self.static = {}
        catalog = load_catalog()
        for node in root.findall("bsdf"):
            if node.get("type") == "itu-radio-material":
                kind = node.find("string[@name='type']").get("value")
                params = material_parameters(kind,self.carrier,catalog)
                thickness = node.find("float[@name='thickness']")
                scatter = node.find("float[@name='scattering_coefficient']")
                self.static[node.get("id")] = self.vector(params,.1 if thickness is None else float(thickness.get("value")),
                                                         0. if scatter is None else float(scatter.get("value")))
        self.shapes = {s.get("id").removeprefix("mesh-"):s for s in root.findall("shape")}
        receipt = json.loads((assets/"vehicle-receipt.json").read_text())
        vehicle = Vehicle(assets/"vehicle-receipt.json")
        self.profiles = {k:part_materials(receipt,self.carrier,k) for k in ("nominal","archived_brick","lower_loss")}
        self.local_vehicle = {}
        for row,(vertices,faces,_) in zip(receipt["parts"],vehicle.parts,strict=True):
            part = row["input_mesh"].removeprefix(CAR+"_LOD0-").removesuffix(".ply")
            self.local_vehicle[ACTOR_PREFIX+part] = (vertices,faces)
        self.meshes = {}

    @staticmethod
    def vector(params,thickness,scatter):
        return np.array([params["relative_permittivity"],params["conductivity_S_per_m"],thickness,scatter])

    def pose(self,state):
        # Match the per-part native insertion ordering: local to world in
        # Float64, then native's canonical Float32 vertex representation.
        actor, = state["actors"]
        rot,center = np.asarray(actor["rotation_matrix"]),np.asarray(actor["position_m"])
        np.testing.assert_allclose(rot@rot.T,np.eye(3),atol=1e-7,rtol=0.)
        return {k:((v@rot.T+center).astype(np.float32).astype(np.float64),f)
                for k,(v,f) in self.local_vehicle.items()}

    def triangles(self,name,ids,posed):
        if name in posed:
            vertices,faces = posed[name]
            part = name.removeprefix(ACTOR_PREFIX)
            params = [p[part] for p in self.profiles.values()]
            laws = [self.vector(p,p["thickness_m"],0.) for p in params]
        else:
            if name not in self.meshes:
                shape = self.shapes[name]
                if shape.find("transform") is not None:
                    raise ValueError(f"Unverified static transform: {name}")
                path = self.xml.parent/shape.find("string[@name='filename']").get("value")
                mesh = trimesh.load_mesh(path,process=False,maintain_order=True)
                self.meshes[name] = (np.asarray(mesh.vertices),np.asarray(mesh.faces),
                                     self.static[shape.find("ref").get("id")])
            vertices,faces,law = self.meshes[name]
            laws = [law]*len(self.profiles)
        if np.any(ids>=len(faces)) or np.any(ids<0):
            raise ValueError(f"Unresolved native face ID in {name}")
        return vertices[faces[ids]],laws


def reconstruct(cfg,state,h,offsets,tables,catalog):
    posed = catalog.pose(state)
    radio = cfg["radio"]
    if radio["carrier_hz"]!=catalog.carrier or radio["tx_polarization"]!="V" or radio["rx_polarization"]!="V":
        raise ValueError("Reconstruction expects the frozen Town02 V/V single-carrier release")
    tx = np.asarray(state["tx_port_positions"],dtype=np.float64)
    rx = np.asarray(state["rx_port_positions"],dtype=np.float64)
    tx_rot,rx_rot = [rotations(np.asarray(state[k],dtype=np.float64)) for k in
                     ("tx_port_orientations_rad","rx_port_orientations_rad")]
    shape = h.shape
    channels = {k:np.zeros(shape,np.complex128) for k in MODES}
    classes = {k:np.zeros(shape,np.complex128) for k in CLASSES}
    physics = {k:np.zeros(shape,np.complex128) for k in CLASSES}
    native = np.zeros(shape,np.complex128)
    unique,geometry_unique = set(),set()
    counts,finite_counts,raw_material_counts = Counter(),Counter(),Counter()
    vehicle_profiles = {k:np.zeros(shape,np.complex128) for k in ("archived_brick","lower_loss")}
    miss = defaultdict(list)
    ang = defaultdict(list)
    for tab in tables:
        objects = json.loads(str(tab["object_map_json"]))
        t,u = tab["tx_port"],tab["user"]
        np.testing.assert_array_equal(tab["source_positions"],tx[t])
        np.testing.assert_array_equal(tab["target_positions"],rx[u])
        if np.any(tab["rx_element"]!=0) or np.any(~np.isin(tab["interaction_types"],[0,1])):
            raise ValueError("Only receiver port 0 and supported native LOS/specular rows are admitted")
        indices = u*shape[2]+t
        # This independent native label decomposition is used only for
        # evaluation and never passed to the physical field functions.
        labels = np.asarray(tab["coefficient"],np.complex128)[:,None]*np.exp(
            -2j*np.pi*np.asarray(tab["delay_s"],np.float64)[:,None]*offsets)
        native += aggregate(labels,indices,shape)
        depth = np.count_nonzero(tab["interaction_types"],axis=1)
        for order in np.unique(depth):
            rows = np.flatnonzero(depth==order)
            m = len(rows)
            points = np.concatenate([tx[t[rows],None],tab["vertices"][rows,:order],rx[u[rows],None]],axis=1)
            triangles = np.empty((m,order,3,3))
            stack = np.empty((3,m,order,4))
            car = np.zeros((m,order),bool)
            names = np.empty((m,order),object)
            for j in range(order):
                ids = tab["object_ids"][rows,j]
                for uid in np.unique(ids):
                    mask = ids==uid
                    name = objects[str(int(uid))]
                    names[mask,j] = name
                    triangles[mask,j],laws = catalog.triangles(name,tab["primitive_ids"][rows[mask],j],posed)
                    stack[:,mask,j] = np.asarray(laws)[:,None,:]
                    car[mask,j] = name in posed
                    if name in posed:
                        raw_material_counts[name.removeprefix(ACTOR_PREFIX)] += int(np.count_nonzero(mask))
            normals = np.cross(triangles[:,:,1]-triangles[:,:,0],triangles[:,:,2]-triangles[:,:,0])
            norms = np.linalg.norm(normals,axis=-1)
            if np.any(norms<1e-12):
                raise ValueError("Native primitive resolved to a degenerate triangle")
            normals /= norms[...,None]
            operands = dict(normals=normals,materials=stack[0],tx=tx_rot[t[rows]],rx=rx_rot[u[rows]],
                            carrier=np.asarray(catalog.carrier),offsets=offsets)
            at_recorded = wave_cpu(radio,dict(**operands,legs=np.diff(points,axis=1)))
            if order:
                rebuilt,valid = intersections(points[:,0],points[:,-1],triangles,normals)
            else:
                rebuilt,valid = points,np.ones(m,bool)
            legs = np.diff(rebuilt,axis=1)
            at_finite = wave_cpu(radio,dict(**operands,legs=legs))
            at_finite[~valid] = 0.
            cls = np.full(m,"los" if order==0 else "static_single" if order==1 else "static_multi",dtype="U16")
            if order:
                cls[car.any(axis=1)] = "vehicle_static"
                cls[car.all(axis=1)] = "vehicle_only"
            first = np.zeros(m,bool)
            for i,row in enumerate(rows):
                identity = (int(indices[row]),tuple(names[i]),tuple(map(int,tab["primitive_ids"][row,:order])))
                first[i] = identity not in unique
                unique.add(identity)
                geometry_unique.add((*identity,tab["vertices"][row,:order].tobytes()))
            # If a repeated support has the same link and ordered triangles,
            # the finite-plane solution is identical. Preserve either all
            # occurrences or the first one as a multiplicity ablation.
            links = indices[rows]
            channels["recorded_points"] += aggregate(at_recorded,links,shape)
            channels["solved_finite"] += aggregate(at_finite,links,shape)
            channels["solved_finite_unique_support"] += aggregate(at_finite[first],links[first],shape)
            static = ~car.any(axis=1)
            channels["solved_finite_no_vehicle"] += aggregate(at_finite[static],links[static],shape)
            vehicle = ~static
            if vehicle.any():
                for profile,materials in zip(vehicle_profiles,stack[1:],strict=True):
                    alternate = wave_cpu(radio,dict(operands,materials=materials,legs=legs))
                    alternate[~valid] = 0.
                    vehicle_profiles[profile] += aggregate(alternate[vehicle],links[vehicle],shape)
            for category in np.unique(cls):
                subset = cls==category
                classes[category] += aggregate(labels[rows[subset]],links[subset],shape)
                physics[category] += aggregate(at_finite[subset],links[subset],shape)
                counts[category] += int(subset.sum())
                finite_counts[category] += int((subset&valid).sum())
            if order:
                dist = abs(np.sum((points[:,1:-1]-triangles[:,:,0])*normals,axis=-1))
                miss["static"].extend(dist[~car].tolist())
                miss["vehicle"].extend(dist[car].tolist())
                if np.any(car&valid[:,None]):
                    delta = np.linalg.norm(rebuilt[:,1:-1]-points[:,1:-1],axis=-1)
                    ang["vehicle"].extend(delta[car&valid[:,None]].tolist())
    np.testing.assert_allclose(native,h,atol=2e-10,rtol=3e-5)
    actor = classes["vehicle_only"]+classes["vehicle_static"]
    scale = max(power(h),1e-30)
    populated = {k:dict(rows=counts[k],finite_rows=finite_counts[k],native_energy_over_all=power(classes[k])/scale,
                       independent_EM=complex_errors(physics[k],classes[k])) for k in counts}
    report = dict(rows=sum(counts.values()),finite_rows=sum(finite_counts.values()),classes=populated,
                  unique_geometric_supports=len(unique),unique_recorded_point_supports=len(geometry_unique),
                  independent_EM={k:complex_errors(v,h) for k,v in channels.items()},
                  raw_vehicle_hit_material_counts=dict(raw_material_counts),
                  native_vertex_distance_to_triangle_plane_m={k:percentiles(v) for k,v in miss.items()},
                  vehicle_image_point_change_from_native_point_m=percentiles(ang["vehicle"]),
                  frozen_mesh_material_sensitivity={k:power(v-physics["vehicle_only"]-physics["vehicle_static"])/scale
                                                    for k,v in vehicle_profiles.items()},
                  exact_native_vehicle_omission_nmse=power(actor)/scale,
                  static_vehicle_interference_over_total=2*float(np.vdot(native-actor,actor).real)/scale)
    return report,channels,actor


def paired(channels,models,vehicle,noise):
    targets = {k:v for k,v in channels.items()}
    control,car = targets["control"],vehicle["control"]
    metrics = {k:evaluate_actions(targets,{tag:m[k] for tag,m in models.items()},noise) for k in MODES}
    for tag in sorted(set(targets)-{"control"}):
        delta = targets[tag].astype(np.complex128)-control
        omitted = vehicle[tag]-car
        affected = power(delta)/max(power(control),1e-30)
        metrics.setdefault("vehicle_omission",{})[tag] = (power(omitted)/power(delta)
                                                          if affected>max(1e-16,10*noise) else None)
    return metrics


def fold(path,catalog,noise):
    outputs,actions = {},{}
    with h5py.File(path,"r") as db:
        for name,group in db.items():
            cfg = json.loads(group.attrs["config"])
            native,pred,actor = {},{},{}
            records = {}
            for tag,g in group.items():
                if "path_tables" not in g:
                    continue
                physical = json.loads(g["physical_json"].asstr()[()])
                h = g["H"][:]
                tables = (table_dict(b) for b in g["path_tables"].values())
                records[tag],pred[tag],actor[tag] = reconstruct(cfg,physical,h,g["frequency_offsets_hz"][:],tables,catalog)
                native[tag]=h
            outputs[name]=records
            if len(records)>1:
                actions[name]=paired(native,pred,actor,noise)
    frames = [r for group in outputs.values() for r in group.values()]
    summary = dict(frames=len(frames),paired_groups=len(actions),rows=sum(r["rows"] for r in frames),
                   unique_geometric_supports=sum(r["unique_geometric_supports"] for r in frames),
                   unique_recorded_point_supports=sum(r["unique_recorded_point_supports"] for r in frames),
                   finite_rows=sum(r["finite_rows"] for r in frames),classes={})
    for mode in MODES:
        summary[mode] = dict(CSI_nmse=percentiles([r["independent_EM"][mode]["nmse"] for r in frames]),
                             delta_nmse=percentiles([v["delta_nmse"] for m in actions.values()
                             for v in m[mode]["actions"].values() if v["delta_nmse"] is not None]),
                             regret=percentiles([m[mode]["regret_bits_per_s_Hz"] for m in actions.values()]))
    for category in CLASSES:
        values = [r["classes"][category] for r in frames if category in r["classes"]]
        summary["classes"][category] = dict(rows=sum(v["rows"] for v in values),
                                            finite_rows=sum(v["finite_rows"] for v in values),
                                            CSI_nmse=percentiles([r["independent_EM"]["nmse"] for r in values]))
    summary["exact_vehicle_omission_CSI_nmse"] = percentiles([r["exact_native_vehicle_omission_nmse"] for r in frames])
    summary["exact_vehicle_omission_delta_nmse"] = percentiles([v for m in actions.values()
                                                                for v in m["vehicle_omission"].values() if v is not None])
    return dict(summary=summary,frames=outputs,paired=actions)


def file_tables(folder):
    for path in sorted(folder.glob("paths-*.npz")):
        with np.load(path,allow_pickle=False) as d:
            yield dict(d.items())


def cost(catalog):
    root = BASE/"production-01/cost-gpu-0/full64"
    predictions,actor,channels,metrics = {},{},{},{}
    for key in ("moving","moving_with_joint_action"):
        folder = root/key/"complete_paths"
        cfg = json.loads((folder/"native-config.json").read_text())
        physical = json.loads((folder.parent/"physical-state.json").read_text())
        with np.load(folder/"channel.npz",allow_pickle=False) as d:
            h = d["H"]
            metrics[key],predictions[key],actor[key] = reconstruct(cfg,physical,h,d["frequency_offsets_hz"],
                                                                   file_tables(folder),catalog)
        metrics[key]["time_s"] = physical["timestamp"]
        channels[key]=h
    a,b = channels.keys()
    delta = channels[b].astype(np.complex128)-channels[a]
    return dict(per_pose=metrics,scope="Joint action and scene-time change between 0.9 s and 1.2 s",
                native_vehicle_omission_of_coupled_delta=power(actor[b]-actor[a])/max(power(delta),1e-30),
                native_coupled_delta_relative_energy=power(delta)/max(power(channels[a]),1e-30),
                coupled_delta_EM_nmse={k:power(predictions[b][k]-predictions[a][k]-delta)/max(power(delta),1e-30)
                                        for k in MODES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cost-only",action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    begin = perf_counter()
    nominal=BASE/"production-01/cost-gpu-0/full64/moving/complete_paths/native-config.json"
    catalog = SpecularFaces(json.loads(nominal.read_text()),BASE/"town-assets")
    result = dict(
        scope="Native-support diagnostic. Uses native object/triangle identities at the evaluated pose; fields are independently computed. Training and validation path-labeled states only.",
        static_visibility="Candidate paths inherited from native solver; finite segment and triangle constraints verified. No independent visibility search.",
        solver_policy="Frozen 2.8 GHz V/V, LOS/specular only",
        cost=cost(catalog),folds={},sources={str(nominal):digest(nominal)},
    )
    if not args.cost_only:
        noise = read_schedule()["repeat_floor"]
        for scale in ("reduced","full64"):
            for split in ("train","validation"):
                f = RUN_ROOT/"merged"/scale/split/"native.h5"
                run = json.loads((f.parent/"run.json").read_text())
                actual = digest(f)
                if actual != run["merged_h5_sha256"]:
                    raise ValueError(f"Frozen fold digest changed: {f}")
                result["sources"][str(f)] = actual
                result["folds"][f"{scale}/{split}"]=fold(f,catalog,noise)
                print(f"Completed {scale}/{split}: {result['folds'][f'{scale}/{split}']['summary']['frames']} states",flush=True)
    result["wall_s"] = perf_counter()-begin
    args.out.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.out,result)


if __name__=="__main__":
    main()
