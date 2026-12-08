"""Identical grouped data, training budgets and decision protocol for comparisons."""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import resource

import h5py
import numpy as np
from scipy.stats import spearmanr

from wiwo_ma.platform.config import frequency_offsets
from .model import ChannelModel, pack
from .operators import PhysicalOperators
from .pilot import ACTIONS, SCHEMA, settings

DEFAULT_MODELS = ("direct","geo_direct","physical","ac_nes","surface","no_los",
                  "no_material","no_rotation","unpaired","fixed_depth2")


def select(values,indices):
    return {key:value[indices] for key,value in values.items()}


def aggregate(values):
    values = np.asarray(values,float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0,median=None,p95=None,mean=None)
    return dict(n=len(values),median=float(np.median(values)),p95=float(np.quantile(values,.95)),mean=float(values.mean()))


def prepare_data(path,variant="normal"):
    elapsed = perf_counter()
    split, targets, states, configs, timings, controls, methods = [],[],[],[],[],[],[]
    prepared, bases, labels, los_reference, frontend_checks = [],[],[],[],[]
    cache = {}
    with h5py.File(path,"r") as f:
        if f.attrs["schema"]!=SCHEMA or not f.attrs["complete"]:
            raise ValueError("Expected a complete AC-NES dataset")
        manifest = {key:(value.item() if isinstance(value,np.generic) else value) for key,value in f.attrs.items()}
        for group in f.values():
            config = json.loads(group.attrs["config"])
            # Geometry and radio scope are constant in this pilot. Poses and
            # actor vertices are read afresh for each individual state.
            key = json.dumps([config["scene"],config["radio"]],sort_keys=True)
            if key not in cache:
                cache[key] = PhysicalOperators(config)
            operator = cache[key]
            H = group["H"][:]
            valid = group["rx_valid"][:]
            action_names = json.loads(group.attrs["action_names"])
            if list(ACTIONS)!=action_names or len(H)!=len(ACTIONS):
                raise ValueError("Invalid counterfactual group")
            data = [json.loads(row) for row in group["state"].asstr()[:]]
            for a,state in enumerate(data):
                p = operator.prepare(state,rotation=variant!="no_rotation",material=variant!="no_material")
                np.testing.assert_array_equal(p.mask(),valid[a])
                if a and (data[0]["timestamp"]!=state["timestamp"] or
                          data[0]["actors"]!=state["actors"] or data[0]["rx_port_positions"]!=state["rx_port_positions"]):
                    raise ValueError("Mechanics intervention changed environmental context")
                prepared.append(p)
                bases.append(operator.bases(p))
                targets.append(H[a,p.users,p.receivers,p.transmitters,:])
                evidence = json.loads(group["path_summary"].asstr()[a])
                if manifest["label_source"]=="sionna_cpu":
                    pairs = {tuple(pair) for pair in evidence["los_spatial"]}
                    los_reference.append(np.array([(rx//2,tx//2) in pairs for rx,tx in zip(
                        np.repeat(np.arange(len(state["rx_port_map"])),len(state["tx_port_map"])),
                        p.transmitters)]))
                labels.append(H[a])
            split.append(group.attrs["split"])
            methods.append(group.attrs["method"])
            states.append(data)
            configs.append(config)
            controls.append(json.loads(group.attrs["actions"]))
            timings.extend(json.loads(row) for row in group["timing"].asstr()[:])
            frontend_checks.extend(p.geometry_seconds for p in prepared[-len(ACTIONS):])
    group_shape = (len(split),len(ACTIONS))
    packed = {key:array.reshape(*group_shape,*array.shape[1:]) for key,array in pack(prepared,bases).items()}
    targets = np.stack(targets).reshape(*group_shape,*targets[0].shape)
    labels = np.stack(labels).reshape(*group_shape,*labels[0].shape)
    actual_los = None if not los_reference else np.asarray(los_reference).reshape(*group_shape,-1)
    return dict(inputs=packed,target=targets,full_labels=labels,split=np.array(split),methods=np.array(methods),
                states=states,configs=configs,controls=controls,prepared=prepared,manifest=manifest,
                timings=timings,expected_los=actual_los,precompute_seconds=perf_counter()-elapsed,
                geometry_seconds=frontend_checks)


def mse_ratio(predicted,target,floor=1e-30):
    axes = (-2,-1)
    return np.sum(abs(predicted-target)**2,axis=axes)/np.maximum(np.sum(abs(target)**2,axis=axes),floor)


def rates(H,noise=1e-8):
    """Fixed MRT protocol: first valid Rx port, equal power, all users served."""
    H = np.moveaxis(H[:,0,:,:],-1,0)
    beams = H.conj()/np.maximum(np.linalg.norm(H,axis=-1,keepdims=True),1e-15)
    coupling = abs(H@beams.swapaxes(-1,-2))**2/H.shape[1]
    desired = np.diagonal(coupling,axis1=-2,axis2=-1)
    interference = np.maximum(coupling.sum(-1)-desired,0.)
    per_user = np.mean(np.log2(1+desired/(interference+noise)),axis=0)
    return float(per_user.sum()),float(per_user.min()),float(desired.mean())


def metrics(predicted,target,prepared,full_target,expected_los=None):
    delta = target[:,1:]-target[:,:1]
    delta_pred = predicted[:,1:]-predicted[:,:1]
    target_abs = abs(target)
    phase_mask = target_abs>np.max(target_abs,axis=(-2,-1),keepdims=True)*1e-3
    phase_mask &= (target_abs>0)
    phase = abs(np.angle(predicted*target.conj()))
    corr = abs(np.sum(predicted*target.conj(),axis=(-1,-2)))/np.maximum(
        np.linalg.norm(predicted,axis=(-1,-2))*np.linalg.norm(target,axis=(-1,-2)),1e-30)
    gain_error = abs(10*np.log10(np.maximum(np.mean(abs(predicted)**2,axis=(-2,-1)),1e-30)/
                                  np.maximum(np.mean(abs(target)**2,axis=(-2,-1)),1e-30)))
    # Per-action energy uses only genuine active ports. Channel difference
    # errors below the resolution floor are reported, not silently averaged.
    relative_effect = np.sum(abs(delta)**2,axis=(-2,-1))/np.maximum(np.sum(abs(target[:,:1])**2,axis=(-2,-1)),1e-30)
    supported = relative_effect>1e-10
    delta_error = mse_ratio(delta_pred,delta)
    phase_change = (predicted[:,1:]*predicted[:,:1].conj())*(target[:,1:]*target[:,:1].conj()).conj()
    phase_change_ok = phase_mask[:,1:] & phase_mask[:,:1]
    directions = np.real(np.sum(delta_pred*delta.conj(),axis=(-2,-1)))
    delta_norm = np.sqrt(np.sum(abs(delta)**2,axis=(-1,-2))*np.sum(abs(delta_pred)**2,axis=(-1,-2)))
    beat,regret,minimum_regret,beam_regret,rankings,prefs = [],[],[],[],[],[]
    for g in range(len(target)):
        oracle_rates,proxy_rates = [],[]
        for a in range(target.shape[1]):
            p = prepared[g*target.shape[1]+a]
            oracle_rates.append(rates(full_target[g,a]))
            proxy_rates.append(rates(p.assemble(predicted[g,a])))
        oracle_rates,proxy_rates = np.array(oracle_rates),np.array(proxy_rates)
        pick = int(np.argmax(proxy_rates[:,0]))
        beat.append(pick==int(np.argmax(oracle_rates[:,0])))
        regret.append(oracle_rates[:,0].max()-oracle_rates[pick,0])
        minimum_regret.append(oracle_rates[:,1].max()-oracle_rates[pick,1])
        beam_regret.append(oracle_rates[:,2].max()-oracle_rates[pick,2])
        if np.ptp(oracle_rates[:,0])>1e-10 and np.ptp(proxy_rates[:,0])>1e-10:
            rankings.append(spearmanr(oracle_rates[:,0],proxy_rates[:,0]).statistic)
        i,j = np.triu_indices(len(oracle_rates),1)
        oracle_delta = oracle_rates[i,0]-oracle_rates[j,0]
        proxy_delta = proxy_rates[i,0]-proxy_rates[j,0]
        decisive = abs(oracle_delta)>1e-8
        prefs.extend(np.where(abs(proxy_delta[decisive])<=1e-10,.5,
                              (oracle_delta[decisive]*proxy_delta[decisive]>0).astype(float)))
    p0 = prepared[0]
    port_stats = {}
    for port in np.unique(p0.transmitters):
        selected = p0.transmitters==port
        port_stats[str(port)] = aggregate(mse_ratio(delta_pred[:,:,selected],delta[:,:,selected])[supported])
    out = dict(complex_nmse=aggregate(mse_ratio(predicted,target)),delta_nmse=aggregate(delta_error[supported]),
               low_effect_pair_count=int(np.count_nonzero(~supported)),total_pairs=int(supported.size),
               normalized_correlation=aggregate(corr),relative_magnitude_rmse=aggregate(np.sqrt(mse_ratio(abs(predicted),abs(target)))),
               wrapped_phase_error_rad=aggregate(phase[phase_mask]),
               wrapped_phase_change_error_rad=aggregate(abs(np.angle(phase_change))[phase_change_ok]),
               gain_error_db=aggregate(gain_error),
               delay_power_shape_nmse=aggregate(mse_ratio(abs(np.fft.ifft(predicted,axis=-1))**2,
                                                           abs(np.fft.ifft(target,axis=-1))**2)),
               delta_direction_cosine=aggregate(np.divide(directions,delta_norm,out=np.zeros_like(directions),where=delta_norm>0)[supported]),
               delta_direction_accuracy=aggregate((directions[supported]>0).astype(float)),
               decision=dict(top1_accuracy=float(np.mean(beat)),pairwise_preference=aggregate(prefs),
                             rank_spearman=aggregate(rankings),sum_rate_regret=aggregate(regret),
                             min_rate_regret=aggregate(minimum_regret),beam_gain_regret=aggregate(beam_regret)),
               by_action={name:dict(delta_nmse=aggregate(delta_error[:,i][supported[:,i]]),
                                   gt_relative_effect=aggregate(relative_effect[:,i]))
                          for i,name in enumerate(ACTIONS[1:])},by_tx_port=port_stats)
    if expected_los is not None:
        los = np.array([p.los for p in prepared]).reshape(expected_los.shape)
        out["los"] = dict(accuracy=float(np.mean(los==expected_los)),positive=int(expected_los.sum()),
                          negative=int((~expected_los).sum()),false_positive=int(np.sum(los&~expected_los)),
                          false_negative=int(np.sum(~los&expected_los)))
    return out


def fit(kind,data,spec,seed):
    y = data["target"]
    train = np.flatnonzero(data["split"]=="train")
    validation = np.flatnonzero(data["split"]=="validation")
    scale = float(np.sqrt(np.mean(abs(y[train])**2)))
    x = data["inputs"]
    sample = select(x,slice(0,1))
    placeholder = ChannelModel(kind,1,y.shape[-1])
    inputs = placeholder.features(sample).shape[-1]
    # Keep parameter budgets near the AC-NES head (same number of layers).
    outputs = 2 if placeholder.wave else 2*y.shape[-1]
    target_budget = (x["features"].shape[-1]+x["interactions"].shape[-1]+spec["width"]+4)*spec["width"]+2
    width = min(range(8,129),key=lambda w:abs((inputs+w+outputs+2)*w+outputs-target_budget))
    model = ChannelModel(kind,inputs,y.shape[-1],width,seed,scale)
    history = []
    rng = np.random.default_rng(seed)
    start = perf_counter()
    if model.network is None:
        return model,history,perf_counter()-start
    best = np.inf
    best_weights = None
    for epoch in range(spec["epochs"]):
        order = rng.permutation(train)
        train_losses = []
        for first in range(0,len(order),spec["batch_groups"]):
            batch = order[first:first+spec["batch_groups"]]
            train_losses.append(model.train_batch(select(x,batch),y[batch]/scale,
                pair_weight=0. if kind=="unpaired" else spec["pair_weight"],
                delta_floor=spec["delta_floor"],lr=spec["learning_rate"]))
        prediction = model.forward(select(x,validation))[0]*scale
        absolute = float(np.mean(mse_ratio(prediction,y[validation])))
        d = y[validation,1:]-y[validation,:1]
        e = prediction[:,1:]-prediction[:,:1]-d
        floor = spec["delta_floor"]*np.sum(abs(y[validation,:1])**2,axis=(-1,-2))
        paired = float(np.mean(np.sum(abs(e)**2,axis=(-1,-2))/np.maximum(np.sum(abs(d)**2,axis=(-1,-2)),np.maximum(floor,1e-30))))
        score = absolute+(0. if kind=="unpaired" else spec["pair_weight"])*paired
        history.append(dict(epoch=epoch+1,train_absolute=float(np.mean(np.array(train_losses)[:,0])),
                            train_delta=float(np.mean(np.array(train_losses)[:,1])),validation_absolute=absolute,
                            validation_delta_with_floor=paired,selection_score=score))
        if score < best:
            best = score
            best_weights = [p.copy() for p in model.network.parameters]
    if best_weights is None:
        raise ValueError("No finite validation checkpoint")
    for destination,source in zip(model.network.parameters,best_weights):
        destination[:] = source
    return model,history,perf_counter()-start


def benchmark(model,data,ids):
    timings = {k:[] for k in ("geometry","wave_basis","model_and_pack","total")}
    operator = PhysicalOperators(data["configs"][ids[0]])
    for g in ids:
        for state in data["states"][g][:2]:
            start = perf_counter()
            p = operator.prepare(state,maximum_order=1 if model.kind=="physical" else 2,
                                 rotation=model.kind!="no_rotation",material=model.kind!="no_material")
            geom = perf_counter()
            basis = operator.bases(p)
            wave = perf_counter()
            H = model.forward(pack([p],[basis]))[0][0]*model.scale
            p.assemble(H)
            end = perf_counter()
            for key,value in zip(timings,(geom-start,wave-geom,end-wave,end-start)):
                timings[key].append(value)
    return {key:aggregate(value) for key,value in timings.items()}


def run(data_path,spec_path,out,kinds=DEFAULT_MODELS):
    from .simulator import compatibility
    spec = settings(spec_path)
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    base = prepare_data(data_path)
    report = dict(dataset_sha256=hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
                  dataset_bytes=Path(data_path).stat().st_size,source=base["manifest"],models={},
                  split_groups={split:int(np.sum(base["split"]==split)) for split in np.unique(base["split"])},
                  sampling_groups={m:int(np.sum(base["methods"]==m)) for m in np.unique(base["methods"])},
                  oracle_seconds=aggregate([t["total"] for t in base["timings"]]),
                  oracle_geometry_seconds=aggregate([t["geometry_update"] for t in base["timings"]]),
                  mechanics_seconds=aggregate([t["mechanics"] for t in base["timings"]]),
                  precompute_seconds=base["precompute_seconds"],
                  decision_protocol="Six legal candidates per group, same state/time/actor for each; first RX port, equal power MRT, noise=1e-8",
                  delta_relative_energy_floor=1e-10)
    test = np.flatnonzero(np.char.startswith(base["split"],"test_"))
    for kind in kinds:
        variant = kind if kind in ("no_material","no_rotation") else "normal"
        data = prepare_data(data_path,variant) if variant!="normal" else base
        model,history,seconds = fit(kind,data,spec,spec["seed"])
        model.save(out/f"{kind}.npz",dict(compatibility=compatibility(data["configs"][0]),
                    offsets_hz=frequency_offsets(data["configs"][0]).tolist(),
                    dataset_sha256=report["dataset_sha256"],label_scope=report["source"]["label_source"]))
        (out/f"{kind}-history.json").write_text(json.dumps(history,indent=2)+"\n")
        x,y = select(data["inputs"],test),data["target"][test]
        prediction = model.forward(x)[0]*model.scale
        p = [data["prepared"][g*len(ACTIONS)+a] for g in test for a in range(len(ACTIONS))]
        los = None if data["expected_los"] is None else data["expected_los"][test]
        result = metrics(prediction,y,p,data["full_labels"][test],los)
        result["by_split"] = {}
        for split in np.unique(data["split"][test]):
            indices = np.flatnonzero(data["split"][test]==split)
            subset = [p[g*len(ACTIONS)+a] for g in indices for a in range(len(ACTIONS))]
            subset_los = None if los is None else los[indices]
            result["by_split"][split] = metrics(prediction[indices],y[indices],subset,
                                                 data["full_labels"][test[indices]],subset_los)
        result.update(parameters=model.parameter_count,training_seconds=seconds,
                      benchmark_seconds=benchmark(model,data,[test[0],*test[2::7]]),
                      architecture_width=model.width)
        report["models"][kind] = result
        report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(json.dumps(dict(model=kind,nmse=result["complex_nmse"]["median"],delta=result["delta_nmse"]["median"],
                              rank=result["decision"]["top1_accuracy"],training_s=seconds)),flush=True)
    return report


def stress_report(model,data,test):
    """Separate LOS switches and destructive interference from average scores."""
    values = select(data["inputs"],test)
    target = data["target"][test]
    prediction = model.forward(values)[0]*model.scale
    dy = target[:,1:]-target[:,:1]
    dp = prediction[:,1:]-prediction[:,:1]
    p = [data["prepared"][g*len(ACTIONS)+a] for g in test for a in range(len(ACTIONS))]
    visible = np.asarray([item.los for item in p]).reshape(*target.shape[:3])
    changed = visible[:,1:] != visible[:,:1]
    disappeared = visible[:,:1]&~visible[:,1:]
    recovered = ~visible[:,:1]&visible[:,1:]
    energy = np.sum(abs(values["basis"])**2,axis=-2)
    reference_power = abs(target)**2
    # Restrict to links with a reference signal and more than one actual
    # basis contribution. A power deficit of >= 10 dB flags cancellation.
    combined = np.sum(abs(values["basis"])>0,axis=-2)>1
    cancelling = combined & (energy>1e-16) & (reference_power<=.1*energy)
    paired_cancel = np.any(cancelling[:,1:]|cancelling[:,:1],axis=-1)
    error = np.sum(abs(dp-dy)**2,axis=-1)
    effect = np.sum(abs(dy)**2,axis=-1)

    def summarise(mask):
        valid = mask & (effect>1e-20)
        return dict(links=int(mask.sum()),n_action_pairs=int(np.any(mask,axis=-1).sum()),
                    link_delta_nmse=aggregate(error[valid]/effect[valid]))

    return dict(visibility_changes=summarise(changed),los_disappeared=summarise(disappeared),
                los_reappeared=summarise(recovered),destructive_interference=summarise(paired_cancel),
                cancellation_tone_count=int(cancelling.sum()),
                cancellation_tone_nmse=aggregate(abs(prediction-target)[cancelling]**2/
                                                np.maximum(reference_power[cancelling],1e-30)))


def evaluate_checkpoint(data_path,checkpoint):
    from .simulator import compatibility

    model,metadata = ChannelModel.load(checkpoint)
    variant = model.kind if model.kind in ("no_rotation","no_material") else "normal"
    data = prepare_data(data_path,variant)
    if not np.array_equal(frequency_offsets(data["configs"][0]),metadata["offsets_hz"]):
        raise ValueError("Evaluation must use the saved training frequency grid")
    test = np.flatnonzero(np.char.startswith(data["split"],"test_"))
    if not len(test):
        raise ValueError("No held-out action groups")
    idx = [g*len(ACTIONS)+a for g in test for a in range(len(ACTIONS))]
    pred = model.forward(select(data["inputs"],test))[0]*model.scale
    los = None if data["expected_los"] is None else data["expected_los"][test]
    result = metrics(pred,data["target"][test],[data["prepared"][i] for i in idx],
                     data["full_labels"][test],los)
    result["stress"] = stress_report(model,data,test)
    result["benchmark_seconds"] = benchmark(model,data,[test[0],*test[2::7]])
    result["dataset_sha256"] = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    result["matches_training_dataset"] = result["dataset_sha256"]==metadata["dataset_sha256"]
    result["matches_training_scenario"] = compatibility(data["configs"][0])==metadata["compatibility"]
    result["label_source"] = data["manifest"]["label_source"]
    result["model"] = model.kind
    return result
