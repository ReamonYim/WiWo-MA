"""Derived Town02 scene with one actual parked-vehicle mesh moved on a CSV trace."""
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline
import trimesh

from wiwo_ma.platform.config import ROOT, load, validate
from wiwo_ma.platform.physics import BOX_FACES, PhysicalWorld, box_vertices
from wiwo_ma.mechanics import euler_to_matrix
from wiwo_ma.neural_sim.geometry import Visibility

CAR = "Vh_Car_NissanMicra_High_v9"
ACTOR = "csv_vehicle"
ROUTE = "car_coordinate/OneCar/Straight 1 (103.211403, -102.730927, 20.000000)/car1.csv"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_track(path):
    with Path(path).open(newline="") as stream:
        names = ("time_sec","x_b","y_b","z_b","vx_b","vy_b","vz_b")
        table = np.asarray([[float(row[key]) for key in names] for row in csv.DictReader(stream)])
    if table.ndim!=2 or len(table)<4 or not np.isfinite(table).all() or np.any(np.diff(table[:,0])<=0):
        raise ValueError("Trajectory needs at least four finite, strictly timed CSV rows")
    table[:,0] -= table[0,0]
    return table


def archive_tracks(folder):
    records = []
    for path in sorted(folder.rglob("*.csv")):
        entry = {"path":str(path.relative_to(folder)),"sha256":digest(path)}
        try:
            samples = read_track(path)
            entry.update(rows=len(samples), duration_s=float(samples[-1,0]),
                         bounds_m=[samples[:,1:4].min(0).tolist(),samples[:,1:4].max(0).tolist()])
        except (ValueError, KeyError) as error:
            entry["error"] = str(error)
        records.append(entry)
    return records


class Track:
    def __init__(self, path, half_height):
        table = read_track(path)
        self.timestamps = table[:,0]
        samples = np.arange(0,table[-1,0],.1)
        samples = np.r_[samples,table[-1,0]]
        positions = np.column_stack([np.interp(samples,table[:,0],table[:,i]) for i in (1,2,3)])
        self.position = CubicSpline(samples,positions,axis=0)
        velocities = self.position(samples,1)
        if np.min(np.linalg.norm(velocities[:,:2],axis=1))<.5:
            raise ValueError("Track has stops or ambiguous heading")
        yaw = np.unwrap(np.arctan2(velocities[:,1],velocities[:,0]))
        self.yaw = CubicSpline(samples,yaw)
        self.half_height = half_height
        error = np.linalg.norm(self.position(table[:,0])-table[:,1:4],axis=1)
        velocity_error = np.linalg.norm(self.position(table[:,0],1)-table[:,4:7],axis=1)
        dense = np.linspace(0,table[-1,0],801)
        self.evidence = dict(rows=len(table),start_end_s=self.timestamps[[0,-1]].tolist(),
              input_step_min_max_s=[float(np.min(np.diff(self.timestamps))),float(np.max(np.diff(self.timestamps)))],
              world_min_m=table[:,1:4].min(0).tolist(),world_max_m=table[:,1:4].max(0).tolist(),
              interpolation_max_position_error_m=float(error.max()),
              interpolation_p95_velocity_error_m_s=float(np.quantile(velocity_error,.95)),
              max_sampled_speed_m_s=float(np.linalg.norm(self.position(dense,1),axis=1).max()),
              max_sampled_acceleration_m_s2=float(np.linalg.norm(self.position(dense,2),axis=1).max()))

    def pose(self, t):
        actual = float(np.clip(t,0,self.timestamps[-1]))
        xyz = self.position(actual)+[0,0,self.half_height]
        attitude = [np.rad2deg(self.yaw(actual)).item(),0.,0.]
        velocity = self.position(actual,1)
        omega = np.array([0.,0.,self.yaw(actual,1).item()])
        return xyz,attitude,velocity,omega


def compile_vehicle(out):
    from wiwo_ma.platform.town02_materials import validate_strict_scene
    out = Path(out).resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("Derived Town02 XML must be inside the workspace")
    out.mkdir(parents=True,exist_ok=True)
    base = load(ROOT/"configs/platform/town02_strict_itu_64tx_40ue.json")
    validate_strict_scene(base["scene"],base["radio"]["carrier_hz"],verify_meshes=True)
    source = ROOT/base["scene"]["xml_path"]
    data = ET.parse(source)
    xml = data.getroot()
    audit = json.loads((ROOT/base["scene"]["material_audit_path"]).read_text())
    original = {row["mesh"]:row for row in audit["meshes"]}
    components, removed = [],[]
    for shape in xml.findall("shape"):
        ref = shape.find("string[@name='filename']")
        path = source.parent/ref.get("value")
        if path.name.startswith(CAR+"_LOD"):
            xml.remove(shape)
            removed.append(path.name)
            if path.name.startswith(CAR+"_LOD0-"):
                mesh = trimesh.load_mesh(path,process=False)
                binding = original[ref.get("value")]
                components.append((path,mesh.vertices,np.asarray(mesh.faces,np.uint32),
                                   shape.find("ref").get("id"),binding))
        else:
            ref.set("value",str(path.resolve()))
    if len(components)!=6 or len(removed)!=30:
        raise ValueError("Unexpected vehicle group or incomplete LOD evidence")
    vertices = np.concatenate([row[1] for row in components])
    low,high = vertices.min(0),vertices.max(0)
    center, size = (low+high)/2,high-low
    if size[0]<size[1]:
        raise ValueError("Vehicle template major axis is no longer +X/-X")
    package = {}
    evidence = []
    for i,(path,verts,faces,material,binding) in enumerate(components):
        package[f"v{i}"] = verts-center
        package[f"f{i}"] = faces
        evidence.append(dict(input_mesh=path.name,sha256=digest(path),faces=len(faces),
                            material_id=material,assignment=binding.get("status"),
                            source_material_id=binding.get("source_material_id")))
    output_xml = out/"town02-moving.xml"
    data.write(output_xml,encoding="utf-8",xml_declaration=True)
    np.savez_compressed(out/"vehicle.npz",size=size,**package)
    route_path = source.parent/ROUTE
    track = Track(route_path,size[2]/2)
    horizon = np.floor(track.timestamps[-1]/.1)*.1
    base["timing"].update(duration_s=float(horizon),mechanics_dt_s=.01,control_dt_s=.10,csi_dt_s=.05)
    base["actions"] = []
    initial,yaw,_,_ = track.pose(0)
    last,last_yaw,_,_ = track.pose(horizon)
    base["actors"] = [dict(id=ACTOR,size_m=size.tolist(),position_m=initial.tolist(),
                          orientation_deg=yaw,material="metal",
                          trajectory=[dict(time_s=t,position_m=p,orientation_deg=r)
                              for t,p,r in [(0.,initial.tolist(),yaw),(horizon,last.tolist(),last_yaw)]])]
    base["scene"] = dict(name="town02",xml_path=str(output_xml.relative_to(ROOT)))
    base = validate(base)
    setting = out/"dynamic-config.json"
    setting.write_text(json.dumps(base,indent=2)+"\n")
    receipt = dict(source=str(source.relative_to(ROOT)),source_sha256=digest(source),
                   original_validation_status="strict XML and mesh verification passed",
                   derived_sha256=digest(output_xml),vehicle_sha256=digest(out/"vehicle.npz"),
                   configuration_sha256=digest(setting),removed_static_lods=sorted(removed),
                   parts=evidence,car=CAR,original_box_m=[low.tolist(),high.tolist()],
                   track=str(route_path.relative_to(ROOT)),track_sha256=digest(route_path),
                   track_evidence=track.evidence,role="Actor only, existing fixed or mobile communication UEs separate",
                   heading="CSV tangent as yaw, template +X front assumption, zero pitch/roll",
                   mesh_identity="Actual Nissan Micra Town02 mesh; CSV does not identify the driven vehicle",
                   anchor="CSV z assumed road-relative vehicle bottom; mesh raised by half its height",
                   radio="Carry original strict map per-part ITU bindings. Unverified bindings are engineering assumptions.")
    (out/"vehicle-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    (out/"track-inventory.json").write_text(json.dumps(archive_tracks(source.parent/"car_coordinate"),indent=2)+"\n")
    return receipt


class Vehicle:
    def __init__(self, receipt_path):
        folder = Path(receipt_path).parent
        receipt = json.loads(Path(receipt_path).read_text())
        self.scene_path = (folder/"town02-moving.xml").resolve()
        if (digest(folder/"vehicle.npz")!=receipt["vehicle_sha256"] or
                digest(ROOT/receipt["track"])!=receipt["track_sha256"] or
                digest(folder/"town02-moving.xml")!=receipt["derived_sha256"]):
            raise ValueError("Vehicle input provenance changed")
        with np.load(folder/"vehicle.npz",allow_pickle=False) as f:
            self.size = f["size"]
            self.parts = [(f[f"v{i}"],f[f"f{i}"],row["material_id"]) for i,row in enumerate(receipt["parts"])]
        self.track = Track(ROOT/receipt["track"],self.size[2]/2)
        self.local_bvh = Visibility(np.concatenate([v[f] for v,f,_ in self.parts]))

    def blocked(self,start,end,actor):
        center = np.asarray(actor["position_m"])
        rotation = np.asarray(actor["rotation_matrix"])
        return self.local_bvh.blocked((start-center)@rotation,(end-center)@rotation)


class TownWorld(PhysicalWorld):
    """Exact platform mechanical simulation with continuous observed car motion."""
    def __init__(self,config,vehicle):
        self.vehicle = vehicle
        super().__init__(config)
        slots = [a for a in config["actors"] if a["id"]==ACTOR]
        if ((ROOT/config["scene"].get("xml_path","")).resolve()!=vehicle.scene_path or
                len(slots)!=1 or not np.allclose(slots[0]["size_m"],vehicle.size) or
                config["timing"]["duration_s"]>vehicle.track.timestamps[-1]):
            raise ValueError("Vehicle collision envelope and trajectory must match the compiled asset")

    def state(self):
        state = super().state()
        for actor in state["actors"]:
            if actor["id"]==ACTOR:
                xyz,yaw,velocity,omega = self.vehicle.track.pose(self.time)
                rotation = euler_to_matrix(yaw)
                actor.update(position_m=xyz,rotation_matrix=rotation,velocity_m_s=velocity,
                             angular_velocity_rad_s=omega,vertices=box_vertices(self.vehicle.size)@rotation.T+xyz,
                             faces=BOX_FACES)
        return state
