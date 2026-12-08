"""Audit and compare original SDK receipts without opening an RT backend."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.constants import c

from wiwo_ma.neural_sim.experiment import rates
from wiwo_ma.neural_sim.geometry import image_path, point_in_triangles
from wiwo_ma.neural_sim.operators import PhysicalOperators
from wiwo_ma.neural_sim.wave import field, propagation, reflect, rotations, unit
from wiwo_ma.neural_sim_v2.cached import CachedPlanes
from wiwo_ma.neural_sim_v2.field import WaveField, pad_links
from wiwo_ma.neural_sim_v2.train import percentiles
from wiwo_ma.neural_sim_v3.analysis import analyze_folder, match_paths, read_frame
from wiwo_ma.neural_sim_v3.native import LABEL_SOURCE, SCHEMA, digest, nmse
from wiwo_ma.platform.config import ROOT, fingerprint, frequency_offsets
from wiwo_ma.platform.native_rt import spatial_devices
from wiwo_ma.platform.physics import PhysicalWorld
from wiwo_ma.platform.polarized_paths import audit_public_table, reconstruct_cfr


def load_json(path):
    return json.loads(path.read_text())


def complex_errors(prediction, truth):
    prediction,truth = np.asarray(prediction,np.complex128),np.asarray(truth,np.complex128)
    phase_mask = (abs(truth)>max(abs(truth).max()*1e-4,1e-30)) & (abs(prediction)>0)
    truth_power = np.sum(abs(truth)**2)
    pred_power = np.sum(abs(prediction)**2)
    inner = np.vdot(truth,prediction)
    ratio = inner/max(truth_power,1e-30)
    aggregate = float(min(1.,abs(inner)/max(np.sqrt(truth_power*pred_power),1e-30)))
    return dict(nmse=nmse(prediction,truth),
                phase_rad=percentiles(abs(np.angle(prediction[phase_mask]*truth[phase_mask].conj()))),
                normalized_correlation=aggregate, global_amplitude_ratio=float(abs(ratio)),
                global_phase_rad=float(np.angle(ratio)),
                gain_error_abs_db=float(abs(10*np.log10(max(pred_power,1e-30)/max(truth_power,1e-30)))),
                max_abs_error=float(np.max(abs(prediction-truth))))


def frame(folder):
    """Verify actual channel and SDK path arrays against each frame's hashes."""
    cfg,state,h,offsets,rays = read_frame(folder)
    physical_cfg = load_json(folder/"physical-config.json") if (folder/"physical-config.json").is_file() else cfg
    assert state["configuration_sha256"]==fingerprint(physical_cfg)
    assert h.dtype==np.complex64 and np.isfinite(h).all()
    np.testing.assert_array_equal(offsets,frequency_offsets(cfg))
    receipt = load_json(folder/"receipt.json")
    assert receipt["geometry_identity"]=="Passed_actual_SDK_source_target_and_actor_Float32_operands"
    assert receipt["label_source"]==LABEL_SOURCE and receipt["H_shape"]==list(h.shape)
    ns_rx = 2 if cfg["radio"]["rx_polarization"] in ("VH","cross") else 1
    ns_tx = 2 if cfg["radio"]["tx_polarization"] in ("VH","cross") else 1
    tx,_ = spatial_devices(state,"tx",ns_tx)
    rx,rmap = spatial_devices(state,"rx",ns_rx)
    expected_mask = np.arange(h.shape[1])[None,:] < (np.bincount(rmap[:,0])*ns_rx)[:,None]
    with np.load(folder/"channel.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["rx_valid"],expected_mask)
    tables = []
    first_source = 0
    records = []
    for filename in sorted(receipt["file_hashes"]):
        if not filename.startswith("paths-"):
            continue
        with np.load(folder/filename,allow_pickle=False) as archive:
            table = {name:archive[name] for name in archive.files}
        records.append(audit_public_table(table,cfg))
        size = len(table["SDK_sources"])
        assert int(table["first_spatial_source"])==first_source
        np.testing.assert_array_equal(table["SDK_sources"],tx[first_source:first_source+size])
        np.testing.assert_array_equal(table["SDK_targets"],rx)
        np.testing.assert_array_equal(table["SDK_rx_spatial_map"],rmap)
        first_source += size
        tables.append(table)
    assert first_source==len(tx)
    reconstruction = reconstruct_cfr(tables,cfg)
    np.testing.assert_allclose(reconstruction,h,atol=2e-10,rtol=3e-5)
    files = [*receipt["file_hashes"],"receipt.json"]
    reduction = dict(
        state=folder.name,h_shape=list(h.shape),dtype=str(h.dtype),finite_complex=True,nonzero_csi_coefficients=int(np.count_nonzero(h)),
        sha256={name:digest(folder/name) for name in files}, path_tables=records,
        CIR_to_CFR=complex_errors(reconstruction,h),spatial_rays=len(rays),
        recorded_geometry_attestation=receipt["geometry_identity"], csi_bytes_on_disk=(folder/"channel.npz").stat().st_size,
        path_bytes_on_disk=sum((folder/p).stat().st_size for p in files if p.startswith("paths-")),
        initialization_wall_s=receipt["initialization_seconds_separate"], solver_wall_s=receipt["solver_wall_seconds"],
        update_wall_s=receipt["geometry_update_seconds"],
        trace_and_source_setup_wall_s=sum(row["SDK_wall_seconds"] for row in receipt["batches"]),
        cfr_and_path_capture_wall_s=sum(row["CFR_and_capture_wall_seconds"] for row in receipt["batches"]),
        drjit_cumulative_allocator_peak_bytes=receipt["allocator_peak_bytes"])
    return cfg,state,h,offsets,rays,reduction


def admitted_run(folder,stage,count):
    run = load_json(folder/"run.json")
    runtime = load_json(folder/"runtime.json")
    assert (run["schema"],run["stage"],run["status"],run["mitsuba_variant"],run["native_states"])==(
        SCHEMA,stage,"completed","cuda_ad_mono_polarized",count)
    committed = load_json(folder/"completed-states.json")
    assert len(committed)==count and len({row["tag"] for row in committed})==count
    assert runtime["runtime_versions"]["sionna-rt"]=="2.2.0"
    assert runtime["nvidia_smi"]["returncode"]==0 and runtime["device_nodes"]
    for rel,expected in run["sources"].items():
        assert digest(ROOT/rel)==expected, f"Source changed {rel}"
    for row in committed:
        assert load_json(folder/row["tag"]/"receipt.json")==row
    return run,runtime,committed


def analytic(config,state,offsets):
    operator = PhysicalOperators(config)
    prepared = operator.prepare(state,maximum_order=config["rt"]["max_depth"])
    return prepared.assemble(operator.bases(prepared,offsets).sum(1))


def audit_smoke(folder):
    run,runtime,_ = admitted_run(folder,"smoke",2)
    cases = {}
    for name,order in (("los",0),("slab",1)):
        cfg,state,h,offsets,rays,row = frame(folder/name)
        expected = PhysicalWorld(cfg).state()
        for key in ("timestamp","tx_port_positions","rx_port_positions","tx_port_orientations_rad",
                    "rx_port_orientations_rad","tx_port_map","rx_port_map"):
            np.testing.assert_array_equal(state[key],expected[key])
        assert h.shape==(1,2,2,16) and np.count_nonzero(h)>0 and len(rays)==1
        ray = rays[0]
        assert len(ray.word[1])==order
        if order:
            assert ray.word[1][0][0]==1 and abs(ray.points[1,2])<1e-7
        v1 = analytic(cfg,state,offsets)
        v2 = WaveField(cfg)
        direct = pad_links(v2.prepare(state,legs=False).direct,np.asarray(state["rx_port_map"]))[0]
        if order:
            cached = CachedPlanes(v2,[state])
            analytic_v2 = pad_links(cached.predict(state)[0],np.asarray(state["rx_port_map"]))[0]
            fixed = v2.prepare(state)
            heuristic = pad_links(fixed.synthesize(v2.cached_material_interaction()),
                                  np.asarray(state["rx_port_map"]))[0]
            row["unsupported_patch_quadrature_nmse_demo"] = nmse(heuristic,h)
        else:
            analytic_v2 = direct
        geometrical = ray.length/c
        bulk_delay = np.asarray([delay for _,delay in ray.terms.values()])
        comparisons = dict(V1_and_V3_smoke_operator=complex_errors(v1,h),
                           V2_endpoint_LOS_or_cached_specular=complex_errors(analytic_v2,h))
        for result in comparisons.values():
            assert result["nmse"]<1e-5
        wrong_sign = np.zeros_like(h)
        duplicate_fc = np.zeros_like(h)
        for port,(value,delay) in ray.terms.items():
            wrong_sign[port] = value*np.exp(2j*np.pi*delay*offsets)
            duplicate_fc[port] = value*np.exp(-2j*np.pi*delay*(cfg["radio"]["carrier_hz"]+offsets))
        row["phase_convention_negative_controls"] = dict(wrong_offset_sign_nmse=nmse(wrong_sign,h),
                                                          duplicated_carrier_nmse=nmse(duplicate_fc,h))
        row.update(radio=cfg["radio"], bindings_from_configuration=cfg["scene"],
                   sdk_path_length_m=ray.length,path_points_m=ray.points.tolist(),
                   path_interaction_word=ray.word[1], delay_s=bulk_delay.tolist(),
                   geometric_delay_s=geometrical, max_geometric_delay_error_s=float(np.max(abs(bulk_delay-geometrical))),
                   actual_tx_m=state["tx_port_positions"],actual_rx_m=state["rx_port_positions"],
                   tx_port_orientations_rad=state["tx_port_orientations_rad"],
                   rx_port_orientations_rad=state["rx_port_orientations_rad"],
                   cir=[dict(port=port,carrier_gain_real=value.real,carrier_gain_imag=value.imag)
                        for port,(value,_) in ray.terms.items()], comparison=comparisons)
        cases[name] = row
    return dict(scope="Readback of original Sionna CUDA smoke on two tiny scenes; no extra SDK solves",
                gpu_selection=runtime["cuda_visible_devices"], gpu_inventory=runtime["nvidia_smi"]["output"],
                sdk_backend=run["mitsuba_variant"], versions=runtime["runtime_versions"],host=runtime["host"],
                source_hash_count=len(run["sources"]),run_sha256=digest(folder/"run.json"),
                runtime_sha256=digest(folder/"runtime.json"),
                commit_sha256=digest(folder/"completed-states.json"),run_wall_s=run["wall_seconds"],cases=cases)


class AnchorTransport:
    """Finite scene and one anchor. Physical chains and modes use anchor-only data."""
    def __init__(self,config,state,offsets,rays,shape):
        self.cfg,self.state,self.offsets,self.rays,self.shape = config,state,offsets,rays,shape
        self.carrier = config["radio"]["carrier_hz"]
        self.field = WaveField(config)
        if self.field.geometry.surface_index is not None or state["actors"]:
            raise ValueError("This controlled benchmark expects finite stationary geometry without actors")
        self.geometry = self.field.geometry
        supports = {}
        self.unmapped = 0
        for ray in rays:
            if not ray.word[1]:
                continue
            word = []
            for (kind,_),point in zip(ray.word[1],ray.points[1:-1]):
                hits = [index for index,surface in enumerate(self.geometry.static)
                        if abs((point-surface.origin)@surface.normal)<3e-5
                        and point_in_triangles(point[None,:],surface)[0]]
                if kind!=1 or len(hits)!=1:
                    break
                word.append(hits[0])
            if len(word)!=len(ray.word[1]):
                self.unmapped += 1
            else:
                supports.setdefault(tuple(word),set()).update(ray.terms)
        self.supports = {word:np.asarray(sorted(ports),dtype=int) for word,ports in supports.items()}
        self.rx_slots = {(int(ue),int(el)*2+int(pol)):i for i,(ue,el,pol) in enumerate(state["rx_port_map"])}
        self.cached = CachedPlanes(self.field,[state])

    def predict(self,state,kind):
        started = perf_counter()
        rxmap = np.asarray(state["rx_port_map"])
        if kind=="angular":
            h = np.zeros(self.shape,complex)
            tx,rx = np.asarray(state["tx_port_positions"]),np.asarray(state["rx_port_positions"])
            for ray in self.rays:
                outgoing = unit(np.diff(ray.points[:2],axis=0))[0]
                incoming = unit(np.diff(ray.points[-2:],axis=0))[0]
                for port,(coefficient,delay) in ray.terms.items():
                    u,r,t = port
                    delta = outgoing@(ray.points[0]-tx[t])+incoming@(rx[self.rx_slots[(u,r)]]-ray.points[-1])
                    gain = coefficient*np.exp(-2j*np.pi*self.carrier*delta/c)
                    h[port] += gain*np.exp(-2j*np.pi*(delay+delta/c)*self.offsets)
            return h,perf_counter()-started
        if kind=="cache":
            return pad_links(self.cached.predict(state)[0],rxmap)[0],perf_counter()-started
        direct = self.field.prepare(state,self.offsets,legs=False).direct
        h = pad_links(direct,rxmap)[0]
        if kind=="los":
            return h,perf_counter()-started
        radio = self.cfg["radio"]
        for word,ports in self.supports.items():
            tx_id = ports[:,2]
            rx_id = np.array([self.rx_slots[(u,r)] for u,r,_ in ports])
            tx,rx = np.asarray(state["tx_port_positions"])[tx_id],np.asarray(state["rx_port_positions"])[rx_id]
            faces = [self.geometry.static[index] for index in word]
            points,valid = image_path(tx,rx,faces)
            valid = self.geometry.visible(points,np.empty((0,3,3)),valid)
            vectors = np.diff(points,axis=0)
            directions = unit(vectors)
            length = np.linalg.norm(vectors,axis=-1).sum(0)
            antenna = {}
            for side,ids,next_angle in (("tx",tx_id,directions[0]),("rx",rx_id,-directions[-1])):
                local_angles = np.asarray(state[side+"_port_orientations_rad"])[ids]
                pol = np.asarray(state[side+"_port_map"])[ids,-1]
                antenna[side] = field(radio[side+"_pattern"],radio[side+"_polarization"],pol,
                                      rotations(local_angles),next_angle)
            electric = antenna["tx"]
            for i,face in enumerate(faces):
                electric = reflect(electric,directions[i],directions[i+1],face.normal,face.material,self.carrier)
            gain = np.where(valid,np.sum(electric*antenna["rx"],axis=-1),0.)
            h[tuple(ports.T)] += gain[:,None]*propagation(length,self.carrier,self.offsets)
        return h,perf_counter()-started


def evaluate_actions(channels,predictions,noise_level):
    tags = list(channels)
    base = "control"
    control = channels[base]
    results = {}
    for tag in tags:
        truth,predicted = channels[tag],predictions[tag]
        effect = nmse(truth,control)
        delta_numer = float(np.sum(abs((predicted-predictions[base])-(truth-control))**2))
        truth_delta_power = float(np.sum(abs(truth-control)**2))
        mask = (np.minimum(abs(truth),abs(control))>abs(control).max()*1e-4) & (
            np.minimum(abs(predicted),abs(predictions[base]))>0.)
        phase = (predicted*predictions[base].conj())*(truth*control.conj()).conj()
        item = complex_errors(predicted,truth)
        item.update(action_effect=effect,
                    delta_nmse=delta_numer/truth_delta_power if effect>max(1e-16,10*noise_level) else None,
                    action_phase_rad=percentiles(abs(np.angle(phase[mask]))))
        results[tag] = item
    rt_reward=np.array([rates(channels[k])[0] for k in tags])
    proxy_reward=np.array([rates(predictions[k])[0] for k in tags])
    a,b=np.triu_indices(len(tags),1)
    oracle_diff=rt_reward[a]-rt_reward[b]
    proxy_diff=proxy_reward[a]-proxy_reward[b]
    tie = 1e-4
    valid = abs(oracle_diff)>tie
    select = int(np.argmax(proxy_reward))
    best = int(np.argmax(rt_reward))
    positive = [r["delta_nmse"] for r in results.values() if r["delta_nmse"] is not None]
    return dict(complex_csi_nmse=percentiles([v["nmse"] for v in results.values()]),
                delta_nmse_resolved=percentiles(positive),actions=results,
                selected=tags[select],native_best=tags[best],near_tie_bit_s_Hz=tie,
                top1_within_tolerance=bool(rt_reward[best]-rt_reward[select]<=tie),
                regret_bits_per_s_Hz=float(rt_reward[best]-rt_reward[select]),
                pairwise_preference=percentiles(np.where(abs(proxy_diff[valid])<=tie,.5,
                                                        oracle_diff[valid]*proxy_diff[valid]>0)),
                native_rewards=dict(zip(tags,rt_reward.tolist())))


def audit_ma(folder):
    run,runtime,committed = admitted_run(folder,"ma",27)
    original = analyze_folder(folder)
    begin = perf_counter()
    cfg,base,h,offsets,rays,_ = frame(folder/"control")
    operator = AnchorTransport(cfg,base,offsets,rays,h.shape)
    compile_s = perf_counter()-begin
    groups = {row["tag"]:frame(folder/row["tag"]) for row in committed if "__" not in row["tag"]}
    channels = {tag:row[2] for tag,row in groups.items()}
    models = {}
    noise = max(row["CSI_nmse"] for row in original["controls"].values())
    for kind in ("los","cache","specular_transport","angular"):
        rows = {tag:operator.predict(row[1],kind) for tag,row in groups.items()}
        models[kind] = evaluate_actions(channels,{tag:row[0] for tag,row in rows.items()},noise)
        models[kind]["channel_query_wall_s"] = percentiles([row[1] for row in rows.values()])
    return dict(scope="27 original SDK states. Predictor sees control anchor only. One environment, not a test corpus.",
                gpu_selection=runtime["cuda_visible_devices"], total_worker_wall_s=run["wall_seconds"],
                anchor_compile_and_validation_s=compile_s, unmapped_anchor_rays=operator.unmapped,
                supported_specular_words=len(operator.supports),anchor_spatial_rays=len(rays),
                native_path_evolution=original,models=models,
                native_main_frames=[row[-1] for row in groups.values()])


def audit_town(folder):
    run,runtime,committed = admitted_run(folder,"town",19)
    cases = {row["tag"]:frame(folder/row["tag"]) for row in committed}
    native_los = []
    for index in range(3):
        row = cases[f"nominal_{index}"]
        disarmed = cases[f"no_actor_{index}"]
        native_los.append(any(not ray.word[1] for ray in row[4]))
        matches,ambiguous = match_paths(disarmed[4],row[4])
        nominal_from_scene = sum(any(name.startswith("nwt_vehicle_") for _,name in ray.word[1]) for ray in row[4])
        row[-1].update(native_vehicle_spatial_rays=nominal_from_scene, matched_from_no_actor=len(matches),
                       no_actor_spatial_rays=len(disarmed[4]),unresolved_from_no_actor=ambiguous,
                       nominal_relative_CFR=complex_errors(row[2],disarmed[2]))
    return dict(scope="Full static Town02 with one dual-pol spatial link and the moving six-part actor",
                gpu_selection=runtime["cuda_visible_devices"], total_worker_wall_s=run["wall_seconds"],
                nominal_los=native_los,nominal_witness=native_los==[True,False,True],
                vehicle_reflection_in_nominal=any(cases[f"nominal_{i}"][-1]["native_vehicle_spatial_rays"] for i in range(3)),
                frames={name:row[-1] for name,row in cases.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("smoke","ma","town"))
    parser.add_argument("path",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    fn={"smoke":audit_smoke,"ma":audit_ma,"town":audit_town}[args.stage]
    outcome=fn(args.path.resolve())
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as file:
        json.dump(outcome,file,indent=2,allow_nan=False)
        file.write("\n")


if __name__=="__main__":
    main()
