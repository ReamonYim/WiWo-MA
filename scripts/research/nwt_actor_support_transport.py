"""Transport cached actor and mixed triangle sequences through a changed rigid pose."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from nwt_accel_physics import aggregate, intersections, wave_cpu
from nwt_accel_pipeline import atomic_json
from nwt_native_results import complex_errors
from nwt_native_support import ACTOR_PREFIX, SpecularFaces, file_tables, power
from nwt_production import BASE
from wiwo_ma.neural_sim.wave import rotations
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v2.train import percentiles


def actor_labels(tables, offsets, shape):
    """Group native actor paths by link and ordered named primitives.

    The returned support keys require no gain, delay or recorded points
    for transport. The label fields are a separate evaluation target.
    """
    result = {}
    physical = np.zeros(shape,np.complex128)
    rows = 0
    for table in tables:
        objects = json.loads(str(table["object_map_json"]))
        ids = {int(i) for i,name in objects.items() if name.startswith(ACTOR_PREFIX)}
        chosen = np.any(np.isin(table["object_ids"],list(ids))&(table["interaction_types"]==1),axis=1)
        for i in np.flatnonzero(chosen):
            count = np.count_nonzero(table["interaction_types"][i])
            uid = int(table["user"][i])
            tid = int(table["tx_port"][i])
            chain = tuple(zip((objects[str(int(o))] for o in table["object_ids"][i,:count]),
                              map(int,table["primitive_ids"][i,:count]),strict=True))
            signature = (uid,tid,chain)
            result[signature] = result.get(signature,0)+1
            physical[uid,0,tid] += complex(table["coefficient"][i])*np.exp(
                -2j*np.pi*float(table["delay_s"][i])*offsets)
            rows += 1
    return result,physical,rows


def transport(catalog, vehicle, cfg, state, offsets, shape, bank):
    """Compute the equal-time physical field given discrete local topology.

    Each bank key is (user, TX, ((object, primitive), ...)). The local
    actor triangles are moved at query time. Finite image points, material
    action, polarization, gain and phase are independently calculated.
    This narrow operator checks the actor mesh also for visibility.
    Static obstruction outside the supplied support is not included.
    """
    if shape[1]!=1 or any(cfg["radio"][k]!="V" for k in ("tx_polarization","rx_polarization")):
        raise ValueError("Actor transport expects a frozen V/V corpus shape")
    posed = catalog.pose(state)
    tx = np.asarray(state["tx_port_positions"],dtype=np.float64)
    rx = np.asarray(state["rx_port_positions"],dtype=np.float64)
    tx_rot,rx_rot = [rotations(np.asarray(state[k],dtype=np.float64)) for k in
                     ("tx_port_orientations_rad","rx_port_orientations_rad")]
    groups = defaultdict(list)
    channels = {k:np.zeros(shape,np.complex128) for k in ("image","actor_visibility","actor_visibility_once")}
    valid_keys,visible_keys = set(),set()
    for key,multiplicity in bank.items():
        groups[len(key[2])].append((key,multiplicity))
    for order,group in groups.items():
        t,u = np.array([(k[1],k[0]) for k,_ in group]).T
        mult = np.array([m for _,m in group])
        # Groups include different static and dynamic triangles and orders.
        geometry = [[catalog.triangles(name,np.asarray([idx]),posed) for name,idx in key[2]] for key,_ in group]
        triangles = np.array([[face[0][0] for face in row] for row in geometry])
        materials = np.array([[face[1][0] for face in row] for row in geometry])
        normals = np.cross(triangles[:,:,1]-triangles[:,:,0],triangles[:,:,2]-triangles[:,:,0])
        normals /= np.linalg.norm(normals,axis=-1)[...,None]
        points,finite = intersections(tx[t],rx[u],triangles,normals)
        live = points[finite]
        clear = finite.copy()
        if len(live):
            start = live[:,:-1].reshape(-1,3)
            end = live[:,1:].reshape(-1,3)
            actor, = state["actors"]
            clear[finite] = ~vehicle.blocked(start,end,actor).reshape(len(live),order+1).any(1)
        fields = wave_cpu(cfg["radio"],dict(legs=np.diff(points[finite],axis=1),normals=normals[finite],
                          materials=materials[finite],tx=tx_rot[t[finite]],rx=rx_rot[u[finite]],
                          offsets=offsets,carrier=np.asarray(catalog.carrier))) if len(live) else np.empty((0,len(offsets)))
        channels["image"] += aggregate(fields*mult[finite,None],u[finite]*shape[2]+t[finite],shape)
        lifted = fields[clear[finite]]
        selected = u[clear]*shape[2]+t[clear]
        channels["actor_visibility"] += aggregate(lifted*mult[clear,None],selected,shape)
        channels["actor_visibility_once"] += aggregate(lifted,selected,shape)
        valid_keys.update(k for (k,_),keep in zip(group,finite,strict=True) if keep)
        visible_keys.update(k for (k,_),keep in zip(group,clear,strict=True) if keep)
    return channels,valid_keys,visible_keys


def link_omission(h, actor):
    """Actor-only no-support residual on each physically nonzero native link."""
    total_per_link = np.sum(abs(h[:,0])**2,axis=-1)
    car_per_link = np.sum(abs(actor[:,0])**2,axis=-1)
    mask = (total_per_link>=total_per_link.max()*1e-8)&(car_per_link>0)
    links = np.argwhere(mask)
    r = car_per_link[mask]/total_per_link[mask]
    worst = None
    if len(r):
        i = np.argmax(r)
        u,t = map(int,links[i])
        worst = dict(user=u,tx=t,omission_nmse=float(r[i]),native_link_energy=float(total_per_link[u,t]))
    return dict(actor_affected_links=len(links),mask_relative_native_peak_link_energy=1e-8,
                omission_nmse=percentiles(r),worst=worst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output path")
    root = BASE/"production-01/cost-gpu-0/full64"
    asset = BASE/"town-assets"
    vehicle = Vehicle(asset/"vehicle-receipt.json")
    observations = {}
    for key in ("moving","moving_with_joint_action"):
        folder = root/key/"complete_paths"
        cfg = json.loads((folder/"native-config.json").read_text())
        state = json.loads((folder.parent/"physical-state.json").read_text())
        with np.load(folder/"channel.npz",allow_pickle=False) as d:
            h,offsets = d["H"],d["frequency_offsets_hz"]
        bank,href,rows = actor_labels(file_tables(folder),offsets,h.shape)
        observations[key] = dict(cfg=cfg,state=state,offsets=offsets,h=h,bank=bank,href=href,rows=rows)
    catalog = SpecularFaces(cfg,asset)
    cases = {}
    for key,observation in observations.items():
        case = cases[key] = dict(t_s=observation["state"]["timestamp"],native_rows=observation["rows"],
                                 native_keys=len(observation["bank"]),
                                 per_link_vehicle_omission=link_omission(observation["h"],observation["href"]),
                                 transports={})
        for src,proposal in observations.items():
            out,finite,visible = transport(catalog,vehicle,observation["cfg"],observation["state"],
                                           observation["offsets"],observation["h"].shape,proposal["bank"])
            truth = observation["bank"].keys()
            reference = observation["href"]
            measures = {k:complex_errors(h,reference) for k,h in out.items()}
            case["transports"][src] = dict(source_supports=len(proposal["bank"]),raw=measures,
                                           finite=len(finite),visible=len(visible),
                                           native_support_overlap_count=len(truth&proposal["bank"].keys()),
                                           finite_recall=len(finite&truth)/len(truth),
                                           actor_mesh_visible_recall=len(visible&truth)/len(truth),
                                           contribution_energy_ratio=power(out["actor_visibility"])/power(reference))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(a.out,dict(scope="Two native archive poses; both time and joint action change across them",
                           geometry="Finite local-actor transformed triangles plus independent actor-mesh open-segment check",
                           static_visibility="Not searched during candidate carry-forward",cases=cases))


if __name__=="__main__":
    main()
