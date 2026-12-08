"""Original-ray diagnostics and anchor-only wave transport for the formal V3 study."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
from scipy.constants import c
import trimesh

from nwt_native_results import admitted_run, complex_errors, evaluate_actions, frame, load_json
from wiwo_ma.neural_sim.geometry import Geometry, Surface, image_path, point_in_triangles
from wiwo_ma.neural_sim.wave import field, propagation, reflect, rotations, unit
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v2.train import percentiles
from wiwo_ma.neural_sim_v2.visibility import CompiledVisibility
from wiwo_ma.neural_sim_v3.analysis import analyze_folder, match_paths, ray_energy
from wiwo_ma.neural_sim_v3.native import digest, nmse
from wiwo_ma.neural_sim_v3.protocol import ma_actions, ma_branch
from wiwo_ma.platform.config import ROOT

MODES = ("frozen","phase","phase_amplitude","antenna","cached_specular","spherical","dynamic_visibility")


def reconstruct(rays,shape,offsets):
    out = np.zeros(shape,np.complex128)
    for ray in rays:
        for port,(gain,delay) in ray.terms.items():
            out[port] += gain*np.exp(-2j*np.pi*offsets*delay)
    return out


class Package:
    def __init__(self, parent):
        self.parent = parent
        self.frames = {}
        self.ledger = {}
        smoke_hash = digest(parent/"smoke-gpu/run.json")
        for folder,kind,n in (("smoke-gpu","smoke",2),("ma-gpu-formal","ma",27),("town-gpu-formal","town",19)):
            root = parent/folder
            run,runtime,rows = admitted_run(root,kind,n)
            if kind!="smoke":
                assert run["smoke_receipt_sha256"]==smoke_hash
            records = {}
            for row in rows:
                tag = row["tag"]
                values = frame(root/tag)
                cfg,state,h,offsets,rays,proof = values
                assert np.any(h) and len(rays)==sum(x["spatial_path_slots"] for x in proof["path_tables"])
                if kind=="ma":
                    identity = "probe" if "__" in tag else "same_time_action_bank"
                elif kind=="town":
                    identity = ("no_actor_control" if tag.startswith("no_actor") else "paired_blocked_micro_action"
                                if tag.startswith("micro") else "nominal_witness" if tag.startswith("nominal")
                                else "material_sensitivity")
                else:
                    identity = "calibration"
                proof.update(identity=identity,timestamp_s=state["timestamp"],radio=cfg["radio"],rt=cfg["rt"],
                             scene=cfg["scene"],actual_sdk_spatial_tx=len({tuple(x[:3]) for x in state["tx_port_map"]}),
                             actual_sdk_spatial_rx=len({tuple(x[:2]) for x in state["rx_port_map"]}),
                             scene_hash=row["scene_hash"], committed_input_attributes=row.get("extra",{}),
                             raw_bytes=dbsize(root/tag))
                records[tag] = proof
                self.frames[(kind,tag)] = values
            self.ledger[kind] = dict(run=run,runtime=runtime,records=records,
                                      disk_bytes=dbsize(root),run_sha256=digest(root/"run.json"),
                                      completed_index_sha256=digest(root/"completed-states.json"))
        a=self.frames
        ma0=a["ma","control"]
        for (kind,tag),(cfg,state,_,_,_,_) in a.items():
            if kind=="ma":
                base_tag=tag.split("__")[-1]
                reference=a["ma",base_tag]
                if "__" in tag:
                    expected={"repeat":(42,16000),"other_seed":(43,16000),"higher_budget":(42,64000)}
                    assert (cfg["rt"]["seed"],cfg["rt"]["samples_per_src"])==expected[tag.split("__")[0]]
                    changed=deepcopy(cfg)
                    changed["rt"].update(seed=42,samples_per_src=16000)
                    assert changed==reference[0]
                    assert {k:v for k,v in state.items() if k!="configuration_sha256"}=={
                            k:v for k,v in reference[1].items() if k!="configuration_sha256"}
                else:
                    assert (cfg["rt"]["seed"],cfg["rt"]["samples_per_src"])==(42,16000) and cfg==ma0[0]
                    for key in ("timestamp","actors","rx_port_positions","rx_port_orientations_rad","rx_port_map"):
                        assert state[key]==ma0[1][key]
            if kind=="town" and not tag.startswith("no_actor"):
                index=1 if tag.startswith("micro") else int(tag[-1])
                nominal=a["town",f"nominal_{index}"][1]
                for key in ("timestamp","actors","rx_port_positions","rx_port_orientations_rad","rx_port_map"):
                    assert state[key]==nominal[key]
                if not tag.startswith("micro"):
                    assert state==nominal

    def get(self,kind,tag):
        return self.frames[kind,tag]


def dbsize(path):
    return sum(x.stat().st_size for x in path.rglob("*") if x.is_file())


class SceneSupport:
    def __init__(self,cfg):
        started=perf_counter()
        self.geom=Geometry(cfg)
        self.path=ROOT/cfg["scene"].get("xml_path","assets/reflector.xml")
        root=ET.parse(self.path).getroot()
        self.objects={}
        for shape in root.findall("shape"):
            name=shape.get("id")
            self.objects[name.removeprefix("mesh-")]=shape
        self.materials={}
        for mat in root.findall("bsdf"):
            if mat.get("type")!="itu-radio-material":
                continue
            kind=mat.find("string[@name='type']").get("value")
            thickness=mat.find("float[@name='thickness']")
            value=.1 if thickness is None else float(thickness.get("value"))
            self.materials[mat.get("id")]=self.geom.material(kind,value)
        self.meshes={}
        self.primitives={}
        if cfg["scene"]["name"]=="town02":
            shared=ROOT/"artifacts/neural_sim_v2/libvisibility.so"
            self.static=CompiledVisibility(self.geom.visibility,shared) if shared.is_file() else self.geom.visibility
        else:
            self.static=self.geom.visibility
        self.seconds=perf_counter()-started

    def surface(self,name,primitive,point):
        if not self.geom.surface_index:
            result=[s for s in self.geom.static if self.supports(s,point)]
            return result[0] if len(result)==1 else None
        key=(name,primitive)
        if key not in self.primitives:
            shape=self.objects.get(name)
            if shape is None or shape.find("transform") is not None:
                return None
            if name not in self.meshes:
                source=self.path.parent/shape.find("string[@name='filename']").get("value")
                self.meshes[name]=trimesh.load_mesh(source,process=False,maintain_order=True)
            mesh=self.meshes[name]
            if primitive>=len(mesh.faces):
                return None
            triangle=np.asarray(mesh.vertices[mesh.faces[primitive]],float)
            cross=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
            if np.linalg.norm(cross)<1e-10:
                return None
            binding=shape.find("ref").get("id")
            self.primitives[key]=Surface(triangle[None,:],unit(cross),self.materials[binding])
        candidate=self.primitives[key]
        return candidate if self.supports(candidate,point) else None

    @staticmethod
    def supports(surface,point):
        return abs((point-surface.origin)@surface.normal)<8e-5 and bool(point_in_triangles(point[None,:],surface)[0])

    def visible(self,points):
        return not self.static.blocked(points[:-1],points[1:]).any()


def basis_fields(state,ports,radio,steps,faces):
    rxmap=np.asarray(state["rx_port_map"])
    user=np.array([x[0] for x in ports])
    first=(np.r_[0,np.cumsum(np.bincount(rxmap[:,0])[:-1])])[user]
    indices={"tx":np.array([x[2] for x in ports]),"rx":first+np.array([x[1] for x in ports])}
    legs=unit(steps)
    waves={}
    for side,direction in (("tx",legs[0]),("rx",-legs[-1])):
        ind=indices[side]
        waves[side]=field(radio[side+"_pattern"],radio[side+"_polarization"],
                          np.asarray(state[side+"_port_map"])[ind,-1],
                          rotations(np.asarray(state[side+"_port_orientations_rad"])[ind]),
                          np.broadcast_to(direction,(len(ind),3)))
    for i,face in enumerate(faces):
        waves["tx"]=reflect(waves["tx"],legs[i],legs[i+1],face.normal,face.material,radio["carrier_hz"])
    return np.sum(waves["tx"]*waves["rx"],axis=-1)


class Transport:
    def __init__(self,basis,anchor,vehicle=None):
        self.cfg,self.state,self.h,self.offsets,rays,_=anchor
        self.radio=self.cfg["radio"]
        self.carrier=self.radio["carrier_hz"]
        self.basis=basis
        self.vehicle=vehicle
        self.rays=[]
        self.unsupported=0
        self.unique={}
        self.rxpol=2 if self.radio["rx_polarization"] in ("VH","cross") else 1
        self.txpol=2 if self.radio["tx_polarization"] in ("VH","cross") else 1
        self.rxs={(u,e):i for i,(u,e,p) in enumerate(self.state["rx_port_map"]) if p==0}
        for ray in rays:
            words=ray.word[1]
            faces=tuple(basis.surface(name,prim,point) if kind==1 else None for (kind,name),prim,point in
                        zip(words,ray.primitives,ray.points[1:-1]))
            supported=not any(face is None for face in faces)
            if not supported:
                self.unsupported+=1
            ports=list(ray.terms)
            old=np.array([ray.terms[p][0] for p in ports])
            delay=np.array([ray.terms[p][1] for p in ports])
            v=np.diff(ray.points,axis=0)
            g=basis_fields(self.state,ports,self.radio,v,faces) if supported else None
            norm=float(np.sum(abs(g)**2)) if supported else 0.
            scale=np.vdot(g,old)/norm if norm>1e-30 else None
            self.rays.append((ray,ports,old,delay,scale,faces))
            if supported:
                geometry_key=(ray.word[0],tuple(id(s) for s in faces))
                self.unique.setdefault(geometry_key,(ports,faces))
        self.ray_count=len(rays)

    def ends(self,state,link):
        u,r,t=link
        return np.asarray(state["tx_port_positions"][t*self.txpol]),np.asarray(state["rx_port_positions"][self.rxs[(u,r)]])

    def waves(self,delay,gain):
        return gain[:,None]*np.exp(-2j*np.pi*delay[:,None]*self.offsets)

    def predict(self,state,mode):
        start=perf_counter()
        if mode=="frozen":
            return self.h,perf_counter()-start,0
        result=np.zeros_like(self.h,dtype=np.complex128)
        skipped=0
        if mode=="cached_specular":
            for (link,_),(ports,faces) in self.unique.items():
                tx,rx=self.ends(state,link)
                chain,inside=image_path(tx[None,:],rx[None,:],faces)
                points=np.concatenate(chain,axis=0)
                if not inside[0] or not self.basis.visible(points):
                    skipped+=1
                    continue
                legs=np.diff(points,axis=0)
                gain=basis_fields(state,ports,self.radio,legs,faces)
                result[tuple(np.asarray(ports).T)] += gain[:,None]*propagation(
                    np.linalg.norm(legs,axis=1).sum(),self.carrier,self.offsets)
            return result,perf_counter()-start,skipped
        actors=state["actors"] if mode=="dynamic_visibility" else []
        for ray,ports,old,delay,scale,faces in self.rays:
            tx,rx=self.ends(state,ray.word[0])
            points=ray.points.copy()
            points[0],points[-1]=tx,rx
            steps=np.diff(points,axis=0)
            old_steps=unit(np.diff(ray.points,axis=0))
            if mode in ("spherical","dynamic_visibility"):
                delta=np.linalg.norm(steps,axis=1).sum()-ray.length
            else:
                delta=old_steps[0]@(ray.points[0]-tx)+old_steps[-1]@(rx-ray.points[-1])
            amp=ray.length/(ray.length+delta) if mode!="phase" else 1.
            gain=old
            if mode in ("antenna","spherical","dynamic_visibility") and scale is not None:
                direction=old_steps if mode=="antenna" else steps
                # Transport a calibrated Jones vector increment, preserving the
                # exact archived anchor amplitudes even at a polarization null.
                mutable=basis_fields(state,ports,self.radio,direction,faces)
                original=basis_fields(self.state,ports,self.radio,old_steps,faces)
                gain=old+scale*(mutable-original)
            if actors and any(self.vehicle.blocked(points[:-1],points[1:],actor).any() for actor in actors):
                skipped+=1
                continue
            g=gain*amp*np.exp(-2j*np.pi*self.carrier*delta/c)
            result[tuple(np.asarray(ports).T)] += self.waves(delay+delta/c,g)
        return result,perf_counter()-start,skipped


def effect_parts(anchor,query):
    _,_,ha,f,ra,_=anchor
    _,_,hq,_,rq,_=query
    matches,ambiguous=match_paths(ra,rq)
    left={i for i,j in matches}
    right={j for i,j in matches}
    old=reconstruct([ra[i] for i in left],ha.shape,f)
    new=reconstruct([rq[j] for j in right],hq.shape,f)
    loss=reconstruct([x for i,x in enumerate(ra) if i not in left],ha.shape,f)
    birth=reconstruct([x for i,x in enumerate(rq) if i not in right],hq.shape,f)
    unqa=Counter(r.word for r in ra)
    unqb=Counter(r.word for r in rq)
    vanished=[r for r in ra if r.word not in unqb]
    appeared=[r for r in rq if r.word not in unqa]
    energy=lambda x:float(np.sum(abs(x)**2))
    return dict(path_match=len(matches),ambiguities=ambiguous,anchor_rays=len(ra),query_rays=len(rq),
                vanished_word_rays=len(vanished),new_word_rays=len(appeared),
                unresolved_or_changed_multiplicity_anchor=len(ra)-len(left)-len(vanished),
                unresolved_or_changed_multiplicity_query=len(rq)-len(right)-len(appeared),
                shared_path_fraction_of_query=len(matches)/max(len(rq),1),
                shared_incoherent_power_fraction_of_query=ray_energy([rq[j] for j in right])/max(ray_energy(rq),1e-30),
                retained_only_CSI_nmse=nmse(new,hq),retained_only_delta_nmse=(
                    nmse(new-old,hq-ha) if nmse(hq,ha)>1e-12 else None),
                delta_energy=energy(hq-ha),matched_delta_energy=energy(new-old),
                unmatched_loss_energy=energy(loss),unmatched_birth_energy=energy(birth),
                unmatched_delta_energy=energy(birth-loss),
                decomposition_nmse=nmse((new-old)+(birth-loss)+ha,hq),
                coupling_energy=energy(hq-ha)-energy(new-old)-energy(birth-loss))


def probe_diagnostics(data):
    probes={}
    for prefix in ("repeat","other_seed","higher_budget"):
        for tag in ("control","x_plus_0.5mm","yaw_plus_0.05deg"):
            base=data.get("ma",tag)
            query=data.get("ma",f"{prefix}__{tag}")
            pairs,ambiguous=match_paths(base[4],query[4])
            deltas=[abs(base[4][i].terms[k][0]-query[4][j].terms[k][0])
                    for i,j in pairs for k in base[4][i].terms.keys() & query[4][j].terms.keys()]
            probes[f"{prefix}__{tag}"]=dict(CFR=complex_errors(query[2],base[2]),matched=len(pairs),
                     max_matched_CIR_absolute_error=max(deltas,default=None),ambiguous=ambiguous,
                     source_seed=query[0]["rt"]["seed"],samples_per_src=query[0]["rt"]["samples_per_src"])
    return probes


def comparisons(context,group,vehicle=None):
    first=next(iter(group))
    start=perf_counter()
    op=Transport(context,group[first],vehicle)
    compile_s=perf_counter()-start
    truth={tag:row[2] for tag,row in group.items()}
    normalized={"control":truth.pop(first),**truth}
    models={}
    predictions={}
    for mode in MODES:
        rows={tag:op.predict(row[1],mode) for tag,row in group.items()}
        received=dict(rows)
        received["control"]=received.pop(first)
        predicted={key:value[0] for key,value in received.items()}
        predictions[mode]=predicted
        out=evaluate_actions(normalized,predicted,1e-13 if vehicle is not None else 0.)
        out["delta_admission"]= ("Relative effect >1e-12 arithmetic guard; native repeat noise unknown"
                                  if vehicle is not None else "Verified exact repeat probes; excludes zero effect")
        out["per_rx_port"]={}
        for u in range(op.h.shape[0]):
            for r in range(op.h.shape[1]):
                out["per_rx_port"][f"{u}:{r}"]=port_summary(predicted,normalized,(u,r,slice(None)))
        out["per_tx_port"]={str(t):port_summary(predicted,normalized,(slice(None),slice(None),t))
                             for t in range(op.h.shape[2])}
        out["per_ue"]={str(u):port_summary(predicted,normalized,(u,slice(None),slice(None)))
                       for u in range(op.h.shape[0])}
        all_actions=list(out["actions"].values())
        out["gain_error_db"]=percentiles([item["gain_error_abs_db"] for item in all_actions])
        offsets=[item["action_phase_rad"]["p95"] for item in all_actions if item["action_phase_rad"]["n"]]
        out["action_phase_per_state_P95_rad"]=percentiles(offsets)
        out["query_wall_s"]=percentiles([row[1] for row in received.values()])
        out["gated_or_invalid_by_state"]={tag:row[2] for tag,row in rows.items()}
        models[mode]=out
    effects={}
    base=normalized["control"]
    for tag in normalized:
        actual=normalized[tag]-base
        pieces={}
        for left,right in zip(MODES[:-1],MODES[1:]):
            left_h=predictions[left][tag]-predictions[left]["control"]
            right_h=predictions[right][tag]-predictions[right]["control"]
            pieces[f"{left}_to_{right}"]=dict(increment_energy=float(np.sum(abs(right_h-left_h)**2)),
                                             residual_energy=float(np.sum(abs(actual-right_h)**2)))
        effects[tag]=pieces
    return dict(physics_only_group=first,anchor_rays=op.ray_count,unmapped_anchor_paths=op.unsupported,
                unique_cached_supports=len(op.unique),anchor_compile_s=compile_s,scene_compile_s=context.seconds,
                models=models,ordered_component_contrast_nonorthogonal=effects)


def port_summary(predicted,truth,selection):
    p0=predicted["control"][selection]
    t0=truth["control"][selection]
    absolute,delta=[],[]
    for key in truth:
        p,t=predicted[key][selection],truth[key][selection]
        absolute.append(nmse(p,t))
        if nmse(t,t0)>1e-16:
            delta.append(nmse(p-p0,t-t0))
    return dict(csi_nmse=percentiles(absolute),delta_nmse=percentiles(delta))


def town_analysis(data,context,vehicle):
    metrics={}
    for t in range(3):
        control=data.get("town",f"no_actor_{t}")
        nominal=data.get("town",f"nominal_{t}")
        native=nominal[4]
        direct=[ray for ray in native if not ray.word[1]]
        from_vehicle=[ray for ray in native if any(name.startswith("nwt_vehicle_") for _,name in ray.word[1])]
        vehicle_static=[ray for ray in from_vehicle if any(not name.startswith("nwt_vehicle_") for _,name in ray.word[1])]
        path_counts=Counter((r.word,r.primitives) for r in native)
        road=[ray for ray in native if "SM_Road_Road_Town02_01_Opt_LOD0" in [name for _,name in ray.word[1]]]
        coherent=lambda rays:float(np.sum(abs(reconstruct(rays,nominal[2].shape,nominal[3]))**2))
        metrics[str(t)]=dict(timestamp_s=nominal[1]["timestamp"],los_spatial_rays=len(direct),
                             nominal_paths=len(native),no_actor_paths=len(control[4]),
                             vehicle_rows=len(from_vehicle),vehicle_static_rows=len(vehicle_static),
                             dominant_path_multiplicities=sorted(path_counts.values(),reverse=True)[:5],
                             actor_vs_no_actor=complex_errors(nominal[2],control[2]),
                             signed_gain_db=float(10*np.log10(coherent(native)/coherent(control[4]))),
                             direct_only_coherent_energy=coherent(direct),nominal_coherent_energy=coherent(native),
                             road_ray_count=len(road),road_coherent_energy=coherent(road),
                             incoherent_energy_times_tones=ray_energy(native)*len(nominal[3]),
                             material_comparisons={name:complex_errors(data.get("town",f"{name}_{t}")[2],nominal[2])
                              for name in ("lower_loss","conductive_parts","archived_brick")},
                             change_from_no_actor=effect_parts(control,nominal))
    group={f"nominal_{t}":data.get("town",f"nominal_{t}") for t in range(3)}
    micro={"nominal_1":data.get("town","nominal_1"),
           **{tag:values for (k,tag),values in data.frames.items() if k=="town" and tag.startswith("micro")}}
    return dict(nominal=metrics,first_pose_anchor_visibility=comparisons(context,group,vehicle),
                blocked_micro_with_same_time_anchor=comparisons(context,micro,vehicle),
                micro_native_effects={tag:effect_parts(micro["nominal_1"],v)
                                      for tag,v in micro.items() if tag!="nominal_1"},
                status="Specular+LOS enabled; diffraction, refraction and diffuse scattering disabled")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=Package(args.source.resolve())
    def write(name,result):
        with (args.out/name).open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    write("native-inventory.json",data.ledger)
    native_ma=analyze_folder(args.source/"ma-gpu-formal")
    group={tag:data.get("ma",tag) for tag in ma_actions(data.get("ma","control")[0])}
    began=perf_counter()
    for tag,actions in ma_actions(group["control"][0]).items():
        state,_=ma_branch(group["control"][0],tag,actions)
        np.testing.assert_array_equal(state["tx_port_positions"],group[tag][1]["tx_port_positions"])
    mechanical=(perf_counter()-began)/len(group)
    write("ma-analysis.json",dict(evolution=native_ma,probes=probe_diagnostics(data),
              coherent_partition={tag:effect_parts(group["control"],v) for tag,v in group.items()},
              baseline_group=comparisons(SceneSupport(group["control"][0]),group),
              same_physical_controls_replay_mean_s=mechanical))
    base=Path(args.source/"town-assets")
    geometry=SceneSupport(data.get("town","nominal_0")[0])
    write("town-analysis.json",town_analysis(data,geometry,Vehicle(base/"vehicle-receipt.json")))


if __name__=="__main__":
    main()
