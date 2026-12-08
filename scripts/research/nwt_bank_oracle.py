"""Budget oracle for the frozen train-only physical propagation memory."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_physics import aggregate, top_links
from nwt_accel_pipeline import atomic_json, digest, event
from nwt_accelerated import build, digest_folds, read_fold
from nwt_native_results import evaluate_actions
from nwt_production import RUN_ROOT, read_schedule
from nwt_proposal import key
from wiwo_ma.neural_sim.model import Network
from wiwo_ma.neural_sim_v2.train import percentiles


BUDGETS = (4, 8, 16, 32, 64)
BUDGET_LABELS = (*map(str, BUDGETS), "all")


@lru_cache
def bitsets(size):
    values = np.arange(2**size)[:, None]
    masks = ((values >> np.arange(size)) & 1).astype(np.float64)
    return masks, masks.sum(1)


def quadratic(values, target):
    gram = (values.conj() @ values.T).real
    linear = -2 * (values.conj() @ target).real
    return gram, linear


def local_choice(gram, linear, seed, limit):
    """Monotone single-add, remove and exchange descent for larger banks."""
    keep = seed.copy()
    for _ in range(4):
        gradient = linear + 2 * (gram @ keep)
        diag = np.diag(gram)
        selected, available = np.flatnonzero(keep), np.flatnonzero(~keep)
        moves = []
        if len(available) and len(selected) < limit:
            gain = gradient[available] + diag[available]
            i = np.argmin(gain)
            moves.append((gain[i], -1, available[i]))
        if len(selected):
            gain = -gradient[selected] + diag[selected]
            i = np.argmin(gain)
            moves.append((gain[i], selected[i], -1))
        if len(selected) and len(available):
            gain = ((-gradient[selected] + diag[selected])[:, None] +
                    (gradient[available] + diag[available])[None, :] -
                    2 * gram[np.ix_(selected, available)])
            i, j = np.unravel_index(np.argmin(gain), gain.shape)
            moves.append((gain[i, j], selected[i], available[j]))
        if not moves:
            break
        gain, drop, add = min(moves)
        if gain >= 0:
            break
        if drop >= 0:
            keep[drop] = False
        if add >= 0:
            keep[add] = True
    return keep


def select_subsets(values, target, exact_limit, baseline=None):
    """Select fixed complex atoms with unit coefficients and a per-link cap."""
    size = len(values)
    gram, linear = quadratic(values, target)
    limits = np.minimum([*BUDGETS, size], size)
    if size <= exact_limit:
        masks, sizes = bitsets(size)
        losses = ((masks @ gram) * masks).sum(1) + masks @ linear
        distinct = {int(k):masks[np.argmin(np.where(sizes <= k, losses, np.inf))].astype(bool)
                    for k in set(limits)}
        return np.stack([distinct[int(k)] for k in limits]), True
    greedy = np.zeros(size, bool)
    losses = list()
    states = list()
    diag = np.diag(gram)
    change = linear + diag
    for _ in range(size):
        i = np.argmin(np.where(greedy, np.inf, change))
        greedy[i] = True
        change = change + 2 * gram[:, i]
        states.append(greedy.copy())
        losses.append(keep_loss(greedy,gram,linear))
    distinct = {}
    for cap in set(limits):
        k = int(cap)
        start = int(np.argmin(np.r_[0., losses[:k]]))
        seed = [states[start-1] if start else np.zeros(size,bool)]
        if baseline is not None:
            seed.extend((baseline[limits==k][0],))
        distinct[k] = min((local_choice(gram,linear,x,k) for x in seed),key=lambda x:keep_loss(x,gram,linear))
    return np.stack([distinct[int(k)] for k in limits]), False


def keep_loss(keep, gram, linear):
    return float(keep @ gram @ keep + linear @ keep)


def energy(x):
    return float(np.sum(abs(x)**2))


def support_metrics(rays, keys, valid):
    if not rays:
        return None
    native = defaultdict(list)
    for ray in rays:
        native[key(ray)].append(ray)
    admitted = set(valid)
    available = set(keys)
    powers = {identity:sum(abs(coefficient)**2 for ray in rows for coefficient,_ in ray.terms.values())
              for identity,rows in native.items()}
    total = max(sum(powers.values()),1e-30)
    return dict(native_families=len(native),native_rays=len(rays),
                bank_exact_identity=len(native.keys() & available),valid_exact_identity=len(native.keys() & admitted),
                bank_incoherent_native_power_fraction=sum(powers[k] for k in native.keys() & available)/total,
                valid_incoherent_native_power_fraction=sum(powers[k] for k in native.keys() & admitted)/total)


def predict(fields, choices, links, shape):
    return np.stack([aggregate(v[k], links[k], shape) for v,k in zip(fields,choices,strict=True)])


def delta_attribution(fields, masks, links, channels, predictions, stable):
    shape=channels.shape[1:]
    rows = []
    e0 = predictions[0]-channels[0]
    for i in range(1,len(channels)):
        ea = predictions[i]-channels[i]
        truth = channels[i]-channels[0]
        denom = max(energy(truth),1e-30)
        common = masks[0] & masks[i]
        additions = masks[i] & ~masks[0]
        removals = masks[0] & ~masks[i]
        common_d = aggregate((fields[i]-fields[0])[common],links[common],shape)
        switched = aggregate(fields[i,additions],links[additions],shape)-aggregate(fields[0,removals],links[removals],shape)
        np.testing.assert_allclose(common_d+switched,predictions[i]-predictions[0],rtol=1e-7,atol=1e-12)
        rows.append(dict(
            truth_delta_relative_energy=energy(truth)/max(energy(channels[0]),1e-30),
            selected_jaccard=float(common.sum()/max((masks[0] | masks[i]).sum(),1)),
            added=int(additions.sum()),removed=int(removals.sum()),
            real_error_correlation=float(np.vdot(e0,ea).real/max(np.sqrt(energy(e0)*energy(ea)),1e-30)),
            control_error_over_delta=energy(e0)/denom,action_error_over_delta=energy(ea)/denom,
            delta_nmse=energy(ea-e0)/denom,shared_control_mask_delta_nmse=energy(stable[i]-stable[0]-truth)/denom,
            common_transport_over_delta=energy(common_d)/denom,switched_field_over_delta=energy(switched)/denom,
            coherent_interference_over_delta=float(2*np.vdot(common_d,switched).real/denom)))
    return rows


def bank_scores(root, scale):
    reference = root/"models"/scale/"seed-1337-epochs-12"
    fitted = root/"accelerated"/"full64-l40-gpu0"
    checkpoints = {
        "proposal_100k":(304,reference/"100k"/"proposal.npz"),
        "proposal_1m":(984,(fitted/"proposal-1m"/"weights.npz" if scale=="full64"
                             else reference/"1m"/"proposal.npz")),
    }
    models = {}
    for label,(width,path) in checkpoints.items():
        with np.load(path,allow_pickle=False) as arrays:
            center, normalization = arrays["mean"],arrays["scale"]
            net = Network([len(center),width,width,1],1337)
            for i,p in enumerate(net.parameters):
                p[:] = arrays[f"param{i}"]
        models[label] = (net,center,normalization)
    return models,{label:digest(path) for label,(_,path) in checkpoints.items()}


def score_masks(score,links):
    mask = np.zeros((len(BUDGET_LABELS),len(score)),bool)
    for i,k in enumerate(BUDGETS):
        mask[i,top_links(score,links,k)] = True
    mask[-1] = True
    return mask


def span_probes(fields, truth, links, absolute_weight, resolved, delta_weight):
    """Diagnose whether coherent coefficients can help within the same bank."""
    predictions = {name:np.zeros_like(truth) for name in ("control_only_ridge","joint_span_oracle")}
    magnitudes = defaultdict(list)
    order = np.argsort(links,kind="stable")
    for link,ids in zip(*grouped_links(links,order),strict=True):
        values = fields[:,ids]
        active = np.any(values != 0.,axis=(0,2))
        if not np.any(active):
            continue
        values = values[:,active]
        goal = truth[:,link]
        a = values[0].T
        n = len(active[active])
        # Penalize deviations from physical unit amplitudes relative to the
        # average control atom power. Fit the Control and keep w across actions.
        ridge = np.sqrt(1e-3*max(np.linalg.norm(a)**2/n,1e-30))
        control_w = np.linalg.lstsq(np.vstack([a,ridge*np.eye(n)]),
                                   np.r_[goal[0],np.full(n,ridge)],rcond=None)[0]
        x = values*absolute_weight[:,None,None]
        d = (values[1:]-values[:1])[resolved]*delta_weight[:,None,None]
        # The joint span is optimistic and has no physical unit-weight constraint.
        design = np.concatenate((x,d),axis=0).transpose(0,2,1).reshape(-1,n)
        target = np.concatenate((goal*absolute_weight[:,None],
                                 (goal[1:]-goal[:1])[resolved]*delta_weight[:,None])).ravel()
        span_w = np.linalg.lstsq(design,target,rcond=1e-10)[0]
        for name,w in (("control_only_ridge",control_w),("joint_span_oracle",span_w)):
            predictions[name][:,link] = np.sum(values*w[None,:,None],axis=1)
            magnitudes[name].extend(abs(w))
    return predictions,{name:percentiles(values) for name,values in magnitudes.items()}


def study_group(memory,rows,exclude,noise,exact_limit,rankers=None,switch_only=False):
    tags = ["control", *(t for t in rows if t!="control")]
    fields, masks, support = [], defaultdict(list), []
    reference = None
    for tag in tags:
        _,state,_,_,rays,_ = rows[tag]
        p = memory.prepare(state,exclude=exclude)
        family = memory.families_index[p.variants]
        links = memory.links[p.variants]
        if reference is None:
            reference = family
            all_keys = [memory.variants[ix].identity for ix in p.variants]
        np.testing.assert_array_equal(family,reference)
        v,valid,_ = memory.waves(state,p.variants)
        fields.append(v)
        masks["deterministic"].append(score_masks(p.features[:,-3]-2*p.features[:,-2],links))
        for name,(model,mean,scale) in (rankers or {}).items():
            logits = model.forward((p.features-mean)/scale)[0][:,0]
            masks[name].append(score_masks(logits,links))
        support.append(support_metrics(rays,all_keys,[all_keys[j] for j in np.flatnonzero(valid)]))
    fields = np.stack(fields)
    masks = {name:np.stack(m) for name,m in masks.items()}
    det = masks["deterministic"]
    shape = rows["control"][2].shape
    native = np.stack([rows[tag][2] for tag in tags]).astype(np.complex128)
    truth = native.reshape(len(tags),-1,shape[-1])
    predicted = {}
    for method,mask in masks.items():
        fixed_method = "fixed_control" if method=="deterministic" else f"fixed_control_{method}"
        for ib,label in enumerate(BUDGET_LABELS):
            if switch_only and label not in ("4","8","16"):
                continue
            predicted[f"{method}_{label}"] = predict(fields,mask[:,ib],links,shape)
            predicted[f"{fixed_method}_{label}"] = predict(
                fields,np.broadcast_to(mask[0,ib],mask[:,ib].shape),links,shape)
    abs_weight = 1/np.sqrt(np.maximum(np.sum(abs(truth)**2,axis=(1,2)),1e-30)*len(tags))
    truth_diff = truth[1:] - truth[:1]
    delta_energy = np.sum(abs(truth_diff)**2,axis=(1,2))
    resolved = delta_energy>max(1e-16,10*noise)*max(energy(truth[0]),1e-30)
    weight = 1/np.sqrt(delta_energy[resolved]*max(int(resolved.sum()),1))
    amplitude = {}
    if switch_only:
        spans,amplitude = span_probes(fields,truth,links,abs_weight,resolved,weight)
        predicted.update({name:value.reshape(native.shape) for name,value in spans.items()})
    order = np.argsort(links,kind="stable")
    count_exact = dict(independent=[0,0],paired=[0,0])
    per_state = np.zeros_like(det)
    paired = np.zeros_like(det[0])
    for link,ix in (() if switch_only else zip(*grouped_links(links,order),strict=True)):
        keep = np.any(fields[:,ix] != 0., axis=(0,2))
        active = ix[keep]
        if not len(active):
            continue
        values = fields[:,active]
        for i in range(len(tags)):
            keep_i = np.any(values[i] != 0.,axis=1)
            if not np.any(keep_i):
                continue
            selected,strict = select_subsets(values[i,keep_i],truth[i,link],exact_limit,det[i][:,active[keep_i]])
            per_state[i][:,active[keep_i]] = selected
            count_exact["independent"][0] += int(strict)
            count_exact["independent"][1] += 1
        inputs = values*abs_weight[:,None,None]
        target = truth[:,link]*abs_weight[:,None]
        diff = (values[1:]-values[:1])[resolved]*weight[:,None,None]
        target_diff = truth_diff[resolved,link]*weight[:,None]
        matrix = np.concatenate((inputs,diff),axis=0).transpose(1,0,2).reshape(len(active),-1)
        target = np.concatenate((target,target_diff)).ravel()
        selected,strict = select_subsets(matrix,target,exact_limit,det[0][:,active])
        paired[:,active] = selected
        count_exact["paired"][0] += int(strict)
        count_exact["paired"][1] += 1
    if not switch_only:
        for ib,label in enumerate(BUDGET_LABELS):
            predicted[f"independent_oracle_{label}"] = predict(fields,per_state[:,ib],links,shape)
            predicted[f"paired_oracle_{label}"] = predict(
                fields,np.broadcast_to(paired[ib],per_state[:,ib].shape),links,shape)
    attribution = {}
    active = np.any(fields != 0.,axis=2)
    for i,tag in enumerate(tags):
        wanted_keys = {key(ray) for ray in rows[tag][4]}
        if wanted_keys:
            native_hit = np.array([candidate in wanted_keys for candidate in all_keys])
            choices = dict(masks)
            if not switch_only:
                choices["independent_oracle"] = per_state
                choices["paired_oracle"] = np.broadcast_to(paired,per_state.shape)
            support[i]["selected_exact_identities"] = {
                f"{method}_{label}":int((native_hit & active[i] & selected[i,ib]).sum())
                for method,selected in choices.items() for ib,label in enumerate(BUDGET_LABELS)}
    for method,mask in masks.items():
        fixed_method = "fixed_control" if method=="deterministic" else f"fixed_control_{method}"
        attribution[method] = {}
        for ib,k in enumerate(BUDGETS):
            if f"{method}_{k}" not in predicted:
                continue
            attribution[method][str(k)] = dict(zip(tags[1:],delta_attribution(
                fields,mask[:,ib],links,native,predicted[f"{method}_{k}"],predicted[f"{fixed_method}_{k}"]),strict=True))
    metrics = {name:evaluate_actions(dict(zip(tags,native,strict=True)),dict(zip(tags,v,strict=True)),noise)
               for name,v in predicted.items()}
    supervision = {tag:dict(
        native_rows=len(rows[tag][4]),
        has_bank_identity=bool(support[i] and support[i]["bank_exact_identity"]),
        relative_delta_energy=energy(truth_diff[i-1])/max(energy(truth[i]),1e-30),
        above_training_delta_gate=bool(delta_energy[i-1]>1e-8*energy(truth[i])),
        action_delta_resolved=bool(resolved[i-1])) for i,tag in enumerate(tags) if i}
    return dict(support=dict(zip(tags,support,strict=True)),subproblems=count_exact,metrics=metrics,
                delta_attribution=attribution,candidates=len(reference),links_with_candidates=len(set(links)),
                supervision_gate=supervision,span_coefficient_magnitude=amplitude)


def grouped_links(links,order):
    if not len(order):
        return [],[]
    sorted_links = links[order]
    split = np.flatnonzero(np.diff(sorted_links))+1
    return sorted_links[np.r_[0,split]], np.split(order,split)


def summarize(groups):
    totals = defaultdict(lambda:defaultdict(list))
    for name,group in groups.items():
        for method,rows in group["metrics"].items():
            d = totals[method]
            for tag,row in rows["actions"].items():
                d["csi_nmse"].append((name,tag,row["nmse"]))
                if row["delta_nmse"] is not None:
                    d["delta_nmse"].append((name,tag,row["delta_nmse"]))
                if row["phase_rad"].get("n"):
                    d["phase_p95_rad"].append((name,tag,row["phase_rad"]["p95"]))
            if rows["pairwise_preference"].get("n"):
                d["preference"].append((name,"",rows["pairwise_preference"]["mean"]))
            for key in ("top1_within_tolerance","regret_bits_per_s_Hz"):
                d[key].append((name,"",rows[key]))
    out = {method:{key:dict(**percentiles([r[-1] for r in rows]),
                             worst=sorted(rows,key=lambda x:x[-1],reverse=key not in ("preference","top1_within_tolerance"))[:3])
                   for key,rows in d.items()} for method,d in totals.items()}
    example = next(iter(groups.values()))["delta_attribution"]
    diagnostics = {
        method:{budget:{key:percentiles([r[key] for g in groups.values()
                                         for r in g["delta_attribution"][method][budget].values()])
                       for key in next(iter(rows.values()))} for budget,rows in levels.items()}
        for method,levels in example.items()}
    support = [r for g in groups.values() for r in g["support"].values() if r is not None]
    exact = {mode:np.sum([g["subproblems"][mode] for g in groups.values()],axis=0).tolist()
             for mode in ("independent","paired")}
    gate = [r for g in groups.values() for r in g["supervision_gate"].values()]
    labeled = [r for r in gate if r["native_rows"] and r["has_bank_identity"]]
    return dict(methods=out,
                support={key:percentiles([r[key] for r in support])
                         for key in support[0] if key!="selected_exact_identities"} if support else {},
                delta_attribution=diagnostics,exact_and_nonempty_subproblems=exact,
                supervision_gate=dict(actions=len(gate),native_labeled_with_bank_hit=len(labeled),
                    delta_term_admitted=sum(r["above_training_delta_gate"] for r in labeled),
                    resolved_without_training_delta_term=sum(r["action_delta_resolved"] and
                        not (r["native_rows"] and r["has_bank_identity"] and r["above_training_delta_gate"])
                        for r in gate)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale",choices=("full64","reduced"),required=True)
    p.add_argument("--root",type=Path,default=RUN_ROOT)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bvh-workers",type=int,default=4)
    p.add_argument("--exact-limit",type=int,default=9)
    p.add_argument("--train-groups",type=int,help="Use the first N lexicographic train groups for diagnostics")
    p.add_argument("--switch-only",action="store_true",
                   help="Compare saved rankers and continuity at budgets 4/8/16 without solving the subset oracle")
    a=p.parse_args()
    if not 1 <= a.exact_limit <= 14 or a.bvh_workers<1 or (a.train_groups is not None and a.train_groups<0):
        p.error("Require exact-limit 1..14, bvh-workers >=1 and train-groups >=0")
    if a.out.exists():
        raise FileExistsError(a.out)
    folds, hashes, plan = digest_folds(a)
    train = read_fold(folds,hashes,plan,"train")
    validation = read_fold(folds,hashes,plan,"validation")
    memory = build(a,train)
    rankers, checkpoint_hashes = bank_scores(a.root,a.scale) if a.switch_only else (None,{})
    noise = read_schedule()["repeat_floor"]
    started = perf_counter()
    results = dict(validation={},train={})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    try:
        for split,rows in (("validation",validation),("train",train)):
            groups = sorted(rows)
            if split=="train" and a.train_groups is not None:
                groups=groups[:a.train_groups]
            for group in groups:
                t = perf_counter()
                results[split][group] = study_group(
                    memory,rows[group],group if split=="train" else None,noise,a.exact_limit,rankers,a.switch_only)
                event("oracle_group",group=group,scale=a.scale,wall_s=perf_counter()-t)
            if groups:
                atomic_json(a.out,dict(
                    scale=a.scale,plan=plan,train_sha256=hashes["train"],validation_sha256=hashes["validation"],
                    train_query_group_excluded_from_bank=True,exact_limit=a.exact_limit,
                    budgets=[4,8,16] if a.switch_only else [*BUDGETS,"all"],
                    switch_only=a.switch_only,checkpoint_hashes=checkpoint_hashes,native_targets_used_for_oracle_only=True,
                    optimization="binary subsets with <=K unit-weight fixed physical waves, exact enumeration for small links, otherwise greedy plus up to four add/drop/exchange steps",
                    all_baseline="coherent sum of all candidates",all_oracle="unconstrained number of selected atoms, unit coefficients",
                    paired_target="one shared family set across poses, mean normalized state error plus mean normalized resolved action-difference error",
                    switch_scope="Saved rankers plus Control-only ridge and joint truncated complex span oracle" if a.switch_only else None,
                    limits="one physical atom per bank family, original bank coverage and finite visibility",
                    elapsed_s=perf_counter()-started,
                    summary={name:summarize(values) for name,values in results.items() if values},by_group=results))
    finally:
        memory.close()


if __name__=="__main__":
    main()
