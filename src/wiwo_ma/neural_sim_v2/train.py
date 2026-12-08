"""Offline fitting and three-seed engineering/native comparison."""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import resource

import h5py
import numpy as np
from scipy.linalg import solve

from wiwo_ma.neural_sim.experiment import rates
from wiwo_ma.neural_sim.model import Network
from wiwo_ma.neural_sim.pilot import ACTIONS, SCHEMA
from .field import WaveField, pad_links
from .simulator import scene_identity


def percentiles(values):
    a = np.asarray(values,float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                p90=float(np.quantile(a,.9)),p95=float(np.quantile(a,.95)),maximum=float(a.max()))


def ratio(error,signal,axes):
    return np.sum(abs(error)**2,axis=axes)/np.maximum(np.sum(abs(signal)**2,axis=axes),1e-30)


def load_groups(path,allow_engineering=False):
    with h5py.File(path,"r") as h:
        source = h.attrs["label_source"]
        if h.attrs["schema"]!=SCHEMA or not h.attrs["complete"]:
            raise ValueError("Incomplete Pilot data")
        if source!="sionna_cpu" and not (allow_engineering and source=="image_reference"):
            raise ValueError("Native labels required. The frozen engineering data needs explicit opt-in.")
        groups = []
        for identity,g in h.items():
            config = json.loads(g.attrs["config"])
            states = [json.loads(line) for line in g["state"].asstr()[:]]
            H = g["H"][:]
            if len(states)!=len(ACTIONS) or len(H)!=len(ACTIONS):
                raise ValueError("Expected complete, same-time paired legal interventions")
            for state in states[1:]:
                for key in ("timestamp","actors","rx_port_positions","rx_port_map"):
                    if state[key]!=states[0][key]:
                        raise ValueError("Counterfactual context differs within group")
            rx_map = np.asarray(states[0]["rx_port_map"],int)
            target = np.stack([h[g["rx_valid"][i]] for i,h in enumerate(H)])
            if target.shape[1]!=len(rx_map):
                raise ValueError("Mismatch between paired labels and RX port count")
            groups.append(dict(id=identity,split=g.attrs["split"],config=config,
                               states=states,target=target,rx_map=rx_map,full=H))
    if any(g["config"]["scene"]!=groups[0]["config"]["scene"] or g["config"]["radio"]!=groups[0]["config"]["radio"] for g in groups):
        raise ValueError("Run the Pilot per fixed scene and radio setting")
    return source,groups


def summary(predicted,groups):
    target = np.stack([g["target"] for g in groups])
    delta = target[:,1:]-target[:,:1]
    delta_pred = predicted[:,1:]-predicted[:,:1]
    axes = (-1,-2,-3)
    abs_nmse = ratio(predicted-target,target,axes)
    effect = ratio(delta,target[:,:1],axes)
    supported = effect>1e-10
    delta_nmse = ratio(delta_pred-delta,delta,axes)
    phase = abs(np.angle(predicted*target.conj()))
    phase_mask = abs(target)>np.max(abs(target),axis=axes,keepdims=True)*1e-3
    phase_change_mask = phase_mask[:,1:] & phase_mask[:,:1] & (abs(predicted[:,1:])>0) & (abs(predicted[:,:1])>0)
    ground_rotation = target[:,1:]*target[:,:1].conj()
    proxy_rotation = predicted[:,1:]*predicted[:,:1].conj()
    phase_change_error = abs(np.angle(proxy_rotation*ground_rotation.conj()))
    correlation = abs(np.sum(predicted*target.conj(),axis=axes))/np.sqrt(np.maximum(
        np.sum(abs(predicted)**2,axis=axes)*np.sum(abs(target)**2,axis=axes),1e-60))
    gain = abs(10*np.log10(np.maximum(np.mean(abs(predicted)**2,axis=axes),1e-30)/
                            np.maximum(np.mean(abs(target)**2,axis=axes),1e-30)))
    delay_true = abs(np.fft.ifft(target,axis=-1))**2
    delay_pred = abs(np.fft.ifft(predicted,axis=-1))**2
    regret,normalized,hit,preferences,near_ties = [],[],[],[],0
    for p,g in zip(predicted,groups):
        truth = np.asarray([rates(h)[0] for h in g["full"]])
        proxy = np.asarray([rates(pad_links(row,g["rx_map"])[0])[0] for row in p])
        best = int(np.argmax(proxy))
        regret.append(truth.max()-truth[best])
        normalized.append((truth.max()-truth[best])/max(np.ptp(truth),1e-12))
        hit.append(truth.max()-truth[best]<=1e-4)
        i,j = np.triu_indices(len(truth),1)
        difference = truth[i]-truth[j]
        valid = abs(difference)>1e-4
        near_ties += int(np.sum(~valid))
        p_diff = proxy[i]-proxy[j]
        preferences.extend(np.where(abs(p_diff[valid])<=1e-4,.5,difference[valid]*p_diff[valid]>0))
    by_holdout = {}
    splits = np.asarray([group["split"] for group in groups])
    for split in np.unique(splits):
        selection = splits==split
        by_holdout[split] = dict(complex_nmse=percentiles(abs_nmse[selection]),
                                delta_nmse=percentiles(delta_nmse[selection[:,None] & supported]))
    return dict(complex_nmse=percentiles(abs_nmse),delta_nmse=percentiles(delta_nmse[supported]),
                suppressed_pairs=int(np.sum(~supported)),wrapped_phase_rad=percentiles(phase[phase_mask]),
                action_phase_error_rad=percentiles(phase_change_error[phase_change_mask]),
                normalized_correlation=percentiles(correlation),
                gain_db=percentiles(gain),delay_domain_nmse=percentiles(ratio(delay_pred-delay_true,delay_true,axes)),
                regret=percentiles(regret),normalized_regret=percentiles(normalized),
                top1_within_1e_4=float(np.mean(hit)),preference=percentiles(preferences),oracle_near_ties=near_ties,
                by_action={name:dict(effect=percentiles(effect[:,i]),
                                     delta=percentiles(delta_nmse[:,i][supported[:,i]]))
                           for i,name in enumerate(ACTIONS[1:])},
                by_holdout=by_holdout,
                by_tx={str(i):percentiles(ratio(predicted[:,:,:,i]-target[:,:,:,i],target[:,:,:,i],(-2,-1)))
                       for i in range(target.shape[3])},
                by_ue={str(i):percentiles(ratio(predicted[:,:,groups[0]["rx_map"][:,0]==i]-
                                                  target[:,:,groups[0]["rx_map"][:,0]==i],
                                                  target[:,:,groups[0]["rx_map"][:,0]==i],axes))
                       for i in np.unique(groups[0]["rx_map"][:,0])})


def fit_interactions(prepared,groups,train_ids,*,ridge,delta_weight,material_penalty=None):
    """Fit a complex directional kernel with paired normal equations."""
    n = prepared[0][0].tx.shape[1]*12
    normal = np.zeros((n,n),complex)
    rhs = np.zeros(n,complex)
    for i in train_ids:
        group = groups[i]
        factors = prepared[i]
        X = np.stack([p.design() for p in factors])
        y = group["target"]-np.stack([p.direct for p in factors])
        # Fit in a scaled feature basis and protect weak action effects.
        power = np.sum(abs(group["target"])**2,axis=(1,2,3))
        flat = X.reshape(len(X),-1,n)
        rows = (flat/np.sqrt(np.maximum(power,1e-30))[:,None,None]).reshape(-1,n)
        targets = (y/np.sqrt(np.maximum(power,1e-30))[:,None,None,None]).ravel()
        normal += rows.conj().T@rows
        rhs += rows.conj().T@targets
        if delta_weight:
            energy = np.sum(abs(group["target"][1:]-group["target"][:1])**2,axis=(1,2,3))
            weights = np.sqrt(delta_weight/np.maximum(energy,max(power[0]*1e-5,1e-30)))
            rows = ((flat[1:]-flat[:1])*weights[:,None,None]).reshape(-1,n)
            targets = ((y[1:]-y[:1])*weights[:,None,None,None]).ravel()
            normal += rows.conj().T@rows
            rhs += rows.conj().T@targets
    diag = np.maximum(np.real(np.diag(normal)),1e-20)
    scale = np.sqrt(diag)
    scaled = normal/(scale[:,None]*scale[None,:])
    if material_penalty is None:
        penalize = np.ones(n)
    else:
        # Preserve material provenance in the base physics and make
        # high-conductivity and dielectric patches regularize differently.
        penalize = np.tile(np.repeat(material_penalty,4),3)
    scaled.flat[::n+1] += ridge*penalize
    estimate = solve(scaled,rhs/scale,assume_a="pos")/scale
    return estimate.reshape(3,-1,2,2)


def fourier_features(state,projection):
    endpoints = []
    for side in ("rx","tx"):
        pos = np.asarray(state[side+"_port_positions"],float)
        ang = np.asarray(state[side+"_port_orientations_rad"],float)
        pol = np.asarray(state[side+"_port_map"])[:,-1,None]
        endpoints.append(np.c_[pos/6,ang,pol])
    rx,tx = endpoints
    shape = (len(rx),len(tx),7)
    actor = np.zeros(5)
    if state["actors"]:
        a = state["actors"][0]
        actor = np.r_[np.asarray(a["position_m"])/6,np.asarray(a["rotation_matrix"])[0,:2]]
    v = np.concatenate([np.broadcast_to(rx[:,None],shape),np.broadcast_to(tx[None],shape),
                        np.broadcast_to(actor,(*shape[:2],5))],axis=-1)
    phases = v@projection
    return np.concatenate([v,np.sin(phases),np.cos(phases)],axis=-1)


def direct_fit(groups,train,val,test,seed,epochs=35):
    projection = np.random.default_rng(seed).normal(0,5,size=(19,24))
    x = np.asarray([[fourier_features(s,projection) for s in g["states"]] for g in groups])
    y = np.asarray([g["target"] for g in groups])
    scale = np.sqrt(np.mean(abs(y[train])**2))
    y = y/scale
    net = Network([x.shape[-1],128,128,2*y.shape[-1]],seed)
    rng = np.random.default_rng(seed)
    history = []
    best = np.inf
    hold = [p.copy() for p in net.parameters]
    nfreq = y.shape[-1]
    for epoch in range(epochs):
        order = rng.permutation(train)
        for start in range(0,len(order),3):
            ids = order[start:start+3]
            feature = x[ids]
            x_ = feature.reshape(-1,x.shape[-1])
            w,back = net.forward(x_)
            pred = (w[:,:nfreq]+1j*w[:,nfreq:]).reshape(y[ids].shape)
            truth = y[ids]
            dims = (-1,-2,-3)
            pwr = np.maximum(np.sum(abs(truth)**2,axis=dims,keepdims=True),1e-6)
            error = 2*(pred-truth)/pwr/(len(ids)*len(ACTIONS))
            delta = truth[:,1:]-truth[:,:1]
            dp = pred[:,1:]-pred[:,:1]
            denom = np.maximum(np.sum(abs(delta)**2,axis=dims,keepdims=True),1e-5*pwr[:,:1])
            adj = .1*(dp-delta)/denom/(len(ids)*(len(ACTIONS)-1))
            error[:,1:] += adj
            error[:,:1] -= adj.sum(1,keepdims=True)
            grad = np.concatenate([error.real,error.imag],axis=-1).reshape(-1,2*nfreq)
            net.update(back,grad,lr=.001)
        p,_ = net.forward(x[val].reshape(-1,x.shape[-1]))
        p = (p[:,:nfreq]+1j*p[:,nfreq:]).reshape(y[val].shape)
        score = float(np.mean(ratio(p-y[val],y[val],(-1,-2,-3))))
        history.append(score)
        if score<best:
            best = score
            hold = [param.copy() for param in net.parameters]
    for a,b in zip(net.parameters,hold):
        a[:] = b
    p,_ = net.forward(x[test].reshape(-1,x.shape[-1]))
    pred = scale*(p[:,:nfreq]+1j*p[:,nfreq:]).reshape(y[test].shape)
    return pred, net,projection,scale,history


def run(path,out,*,allow_engineering=False,nodes=24,seeds=(117,211,347)):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    source,groups = load_groups(path,allow_engineering)
    train = [i for i,g in enumerate(groups) if g["split"]=="train"]
    val = [i for i,g in enumerate(groups) if g["split"]=="validation"]
    test = [i for i,g in enumerate(groups) if g["split"].startswith("test_")]
    if not all((train,val,test)):
        raise ValueError("Need train, validation and held-out groups")
    test_groups = [groups[i] for i in test]
    receipt = dict(label_source=source,data_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                   train_groups=[groups[i]["id"] for i in train],val_groups=[groups[i]["id"] for i in val],
                   held_out_groups=[groups[i]["id"] for i in test],
                   experiment_scope="Engineering reuse of frozen V1 split" if source=="image_reference" else "Native Sionna CPU",
                   decision_tie_bits_per_hz=1e-4,seeds={})
    for seed in seeds:
        row = {}
        radio = groups[0]["config"]
        begin = perf_counter()
        field = WaveField(radio,nodes=nodes,seed=seed)
        prepared = [[field.prepare(state) for state in g["states"]] for g in groups]
        row["offline_geometry_s"] = perf_counter()-begin
        row["offline_patch_bytes"] = field.patches.bytes
        fixed = field.cached_material_interaction()
        material_penalty = 1+np.log1p(field.patches.material[:,1])
        training = perf_counter()
        candidates = [(ridge,fit_interactions(prepared,groups,train,ridge=ridge,delta_weight=.1,material_penalty=material_penalty))
                      for ridge in (.01,.1,1.)]
        scores = [float(np.mean([np.mean(ratio(np.stack([p.synthesize(w) for p in prepared[i]])-
                           groups[i]["target"],groups[i]["target"],(-1,-2,-3))) for i in val]))
                  for _,w in candidates]
        chosen = int(np.argmin(scores))
        ridge,w = candidates[chosen]
        row["interaction_fit_s"] = perf_counter()-training
        row["ridge_calibration"] = dict(candidates=[v[0] for v in candidates],validation_nmse=scores,chosen=ridge)
        meta = dict(schema="wiwo-nwif-v2-a-slab",scene=scene_identity(radio),nodes=nodes,seed=seed,
                    patch_sha256=field.patches.identity,label_source=source,dataset_sha256=receipt["data_sha256"])
        np.savez_compressed(out/f"nwif-{seed}.npz",interaction=w,metadata=json.dumps(meta))
        compare = {"cached_physical":fixed,"nwif":w,"unpaired":fit_interactions(prepared,groups,train,
                          ridge=ridge,delta_weight=0.,material_penalty=material_penalty)}
        for name,coeff in compare.items():
            pred = np.stack([[p.synthesize(coeff) for p in prepared[i]] for i in test])
            row[name] = summary(pred,test_groups)
            row[name]["scene_trainable_real_parameters"] = int(coeff.size*2) if name!="cached_physical" else 0
        without_material = [[field.prepare(state,material=False) for state in group["states"]] for group in groups]
        generic_weight = fit_interactions(without_material,groups,train,ridge=ridge,delta_weight=.1)
        row["no_material_response"] = summary(np.stack([[p.synthesize(generic_weight)
                                              for p in without_material[i]] for i in test]),test_groups)
        row["los"] = summary(np.stack([[p.direct for p in prepared[i]] for i in test]),test_groups)
        for name,flags in (("no_rotation",dict(rotation=False)),("no_dynamic_visibility",dict(dynamic=False))):
            pred = np.stack([[field.prepare(s,**flags).synthesize(w) for s in groups[i]["states"]] for i in test])
            row[name] = summary(pred,test_groups)
        began = perf_counter()
        pred,net,projection,scale,history = direct_fit(groups,train,val,test,seed)
        row["fourier_direct"] = summary(pred,test_groups)
        row["fourier_direct"].update(train_s=perf_counter()-began,parameters=sum(a.size for a in net.parameters))
        np.savez_compressed(out/f"fourier-{seed}.npz",projection=projection,scale=scale,
                            **{f"p{i}":p for i,p in enumerate(net.parameters)})
        (out/f"fourier-{seed}-history.json").write_text(json.dumps(history)+"\n")
        receipt["seeds"][str(seed)] = row
        receipt["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        (out/"results.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
        print(seed,[(name,row[name]["complex_nmse"]["median"],row[name]["delta_nmse"]["median"])
                    for name in ("nwif","cached_physical","fourier_direct")],flush=True)
    return receipt


