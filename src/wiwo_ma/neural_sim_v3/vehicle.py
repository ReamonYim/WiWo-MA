"""Research-only per-part EM assumptions for the existing actual Town02 mesh."""
import json
from pathlib import Path

import numpy as np

from wiwo_ma.platform.config import ROOT
from wiwo_ma.platform.itu_catalog import load_catalog, material_parameters
from wiwo_ma.neural_sim.wave import slab
from wiwo_ma.neural_sim_v2.town import ACTOR, CAR, Vehicle
from .protocol import WITNESS_RX, WITNESS_TIMES, WITNESS_TX, town_config

# Geometry merges dissimilar surfaces. These are sensitivity cases at this carrier,
# not independently measured properties of the Nissan or its constituent materials.
PARTS = {
    "MI_NissanBodyWork2": ("metal", .001, "Conductive body-shell engineering model."),
    "Glass": ("glass", .005, "Uncoated glass proxy; laminate and coatings unknown."),
    "MI_LicensePLate": ("metal", .001, "Conductive backing hypothesis."),
    "M_NIssanDetails": ((2.8,.025), .003, "Mixed trim represented by a polymer-like bracket."),
    "M_NissanInterior": ((2.5,.04), .008, "Mixed internal parts represented by an effective dielectric."),
    "M_NissanWheels": ((4.,.20), .02, "Unsplit wheel and tire represented as a lossy effective dielectric."),
}
PROFILES = ("nominal", "lower_loss", "conductive_parts", "archived_brick")


def part_materials(receipt, carrier, profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown vehicle profile {profile}")
    catalog = load_catalog()
    result = {}
    for row in receipt["parts"]:
        if not row["input_mesh"].startswith(CAR+"_LOD0-"):
            raise ValueError("Unrecognized vehicle asset")
        part = row["input_mesh"].removeprefix(CAR+"_LOD0-").removesuffix(".ply")
        recipe, thickness, reason = PARTS[part]
        if profile=="archived_brick":
            recipe = row["material_id"].removeprefix("mat_")
            thickness = .1
            reason = "Source-map assignment retained as the sensitivity control."
        elif profile=="conductive_parts" and part in ("M_NIssanDetails","M_NissanWheels"):
            recipe,thickness = "metal",.001
            reason = "Upper reflection sensitivity case for unresolved rims and trim."
        elif profile=="lower_loss" and isinstance(recipe,tuple):
            recipe = (max(1.5,recipe[0]-.65),recipe[1]*.2)
            reason += " Lower-loss sensitivity hypothesis."
        elif profile=="lower_loss" and part=="Glass":
            thickness = .003
            reason += " Thin glazing sensitivity hypothesis."
        if isinstance(recipe, str):
            p = material_parameters(recipe,carrier,catalog)
        else:
            epsilon,tan_delta = recipe
            p = dict(relative_permittivity=epsilon, conductivity_S_per_m=(
                     2*np.pi*carrier*8.8541878128e-12*epsilon*tan_delta),
                     loss_tangent_at_carrier=tan_delta)
        result[part] = dict(**p, thickness_m=thickness, carrier_point_hz=carrier,
                            interpretation=reason, measured_on_candidate_car=False)
    if result.keys()!=PARTS.keys():
        raise ValueError("Incomplete specific vehicle part audit")
    return result


def preflight(folder, output):
    from wiwo_ma.neural_sim.geometry import Geometry
    from wiwo_ma.neural_sim_v2.town import TownWorld

    receipt = json.loads((folder/"vehicle-receipt.json").read_text())
    vehicle = Vehicle(folder/"vehicle-receipt.json")
    config = town_config(folder)
    world = TownWorld(config,vehicle)
    start,end = np.asarray([WITNESS_TX]),np.asarray([WITNESS_RX])
    # One real cross-road link and the exact moving mesh. Static BVH builds once.
    geometry = Geometry(config)
    blocked = []
    for t in WITNESS_TIMES:
        actor = next(a for a in world.advance_to(t)["actors"] if a["id"]==ACTOR)
        blocked.append(bool(vehicle.blocked(start,end,actor)[0]))
    static_clear = not geometry.visibility.blocked(start,end)[0]
    if blocked!=[False,True,False] or not static_clear:
        raise RuntimeError("Town02 witness geometry changed")
    if CAR in vehicle.scene_path.read_text():
        raise RuntimeError("Selected vehicle remains in the static overlay")
    angles = np.array([0.,35.,60.,75.])
    carrier = config["radio"]["carrier_hz"]
    archived_xml = ROOT/receipt["source"]
    profiles = {}
    for name in PROFILES:
        materials = part_materials(receipt,carrier,name)
        for material in materials.values():
            te,tm = slab(np.cos(np.deg2rad(angles)),material["relative_permittivity"],
                         material["conductivity_S_per_m"],material["thickness_m"],carrier)
            for key,values in (("te_reflection",te),("tm_reflection",tm)):
                material[key] = [[float(z.real),float(z.imag)] for z in values]
        profiles[name] = materials
    report = dict(status="Geometric_and_material_parameter_preflight",
                  carrier_hz=carrier, archived_scene=str(archived_xml.relative_to(ROOT)),
                  vehicle_receipt=receipt, static_witness_clear=bool(static_clear),
                  actor_witness_blocked=blocked,witness_times_s=WITNESS_TIMES,
                  incidence_degrees=angles.tolist(), profiles=profiles,
                  scope="Local planar response only; no vehicle RT or transmission claim")
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def install_actor(oracle, vehicle, materials):
    """Insert all six individually bound meshes with a single SDK scene rebuild."""
    mi,rt = oracle.mi,oracle.rt
    nodes = []
    for (vertices,faces,_),(part,p) in zip(vehicle.parts,materials.items(),strict=True):
        label = "nwt_vehicle_"+part
        mesh = mi.Mesh(label,len(vertices),len(faces),has_vertex_normals=False)
        params = mi.traverse(mesh)
        params["vertex_positions"] = mi.Float(np.asarray(vertices,np.float32).ravel())
        params["faces"] = mi.UInt(np.asarray(faces,np.uint32).ravel())
        params.update()
        material = rt.RadioMaterial(name="nwt_em_"+part,relative_permittivity=p["relative_permittivity"],
                                     conductivity=p["conductivity_S_per_m"],thickness=p["thickness_m"])
        obj = rt.SceneObject(name=label, mi_mesh=mesh, radio_material=material)
        nodes.append(obj)
        oracle.actors[label] = obj
    oracle.scene.add(nodes)


def expand_parts(state,vehicle,labels):
    actor = next(a for a in state["actors"] if a["id"]==ACTOR)
    return dict(state,actors=[dict(actor,id=label,vertices=verts@actor["rotation_matrix"].T+actor["position_m"])
                              for label,(verts,_,_) in zip(labels,vehicle.parts,strict=True)])
