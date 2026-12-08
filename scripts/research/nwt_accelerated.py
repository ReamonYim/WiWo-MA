"""Resume frozen native training with a tensor worker and batch finite transport."""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np

from nwt_accel_physics import BatchMemory, aggregate, top_links
from nwt_accel_pipeline import Tensor, atomic_json, digest, event, online_batch, online_query, prepare_cached, proposal_examples
from nwt_corpus import Scenes
from nwt_mechanics_fast import BranchWorld
from nwt_native_results import complex_errors, evaluate_actions
from nwt_proposal import key, native_groups, training_examples
from nwt_proposal_eval import direct_features
from nwt_production import BASE, RUN_ROOT, read_schedule
from wiwo_ma.neural_sim.model import Network
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v2.train import percentiles
from wiwo_ma.platform.physics import constrained_target

WIDTHS = {"100k":304,"1m":984}


def read(path):
    return json.loads(path.read_text())


def legacy(archive, hashes, plan, args):
    parent = archive/"models"/args.scale/f"seed-{args.seed}-epochs-{args.epochs}"
    expected = parent/"100k"
    if not expected.is_dir():
        return None
    protocol = read(parent/"protocol.json")
    ledger = read(expected/"receipt.json")
    proof = read(expected/"fit-hashes.json")
    for name in ("proposal.npz","receipt.json"):
        if digest(expected/name) != proof[name]:
            raise ValueError(f"CPU checkpoint digest mismatch: {expected/name}")
    with np.load(expected/"proposal.npz",allow_pickle=False) as values:
        shapes = [(27,304),(304,304),(304,1),(304,),(304,),(1,)]
        weights = [values[f"param{i}"] for i in range(len(shapes))]
        if [p.shape for p in weights] != shapes or any(not np.isfinite(p).all() for p in weights):
            raise ValueError("Invalid archived CPU 100K parameters")
        if not (np.isfinite(values["mean"]).all() and np.isfinite(values["scale"]).all() and np.all(values["scale"]>0)):
            raise ValueError("Invalid archived CPU 100K feature normalization")
    if (protocol["folds"]!=hashes or protocol["seed"]!=args.seed or protocol["epochs"]!=args.epochs
            or ledger["split_plan_sha256"]!=plan or len(ledger["val_cross_entropy"])!=args.epochs
            or ledger["seed"]!=args.seed or not np.isfinite(ledger["val_cross_entropy"]).all()
            or ledger["width"]!=304 or ledger["parameters"]!=101537):
        raise ValueError("Incompatible archived CPU checkpoint")
    event("verified_legacy_100k",path=str(expected),**proof)
    return expected/"proposal.npz"


def digest_folds(args):
    merged=args.root/"merged"
    manifest=read(merged/"manifest.json")
    if (manifest["n_groups"],manifest["states"],manifest["path_labeled_states"])!=(84,504,269):
        raise ValueError("Use the verified native corpus release")
    folds={k:merged/args.scale/k for k in ("train","validation","test")}
    info={k:manifest["folds"][f"{args.scale}/{k}"] for k in folds}
    paths={k:info[k]["merged_h5_sha256"] for k in folds}
    plan=info["train"]["plan_sha256"]
    if any(row["plan_sha256"]!=plan for row in info.values()):
        raise ValueError("Fold plan mismatch")
    seen=set()
    for row in info.values():
        groups=set(row["groups"])
        if seen & groups:
            raise ValueError("Control group duplicated across folds")
        seen.update(groups)
    return folds,paths,plan


def read_fold(folds, hashes, plan, fold):
    start=perf_counter()
    if digest(folds[fold]/"native.h5")!=hashes[fold]:
        raise ValueError(f"Corrupted native fold: {fold}")
    values,actual=native_groups([folds[fold]],fold)
    if actual!=plan:
        raise ValueError(f"Frozen fold identity changed: {fold}")
    event("fold_read",fold=fold,wall_s=perf_counter()-start,groups=len(values),
          states=sum(len(row) for row in values.values()))
    return values


def build(args, train):
    memory=BatchMemory({g:r["control"] for g,r in train.items()},Vehicle(BASE/"town-assets/vehicle-receipt.json"),
                       workers=args.bvh_workers)
    event("scene_memory",wall_s=memory.initialization_s,anchor_groups=len(train),variants=len(memory.variants),
          families=len(memory.families),dropped_native_rows=memory.dropped)
    return memory


def completed_fits(args, paths, plan, archived, tensor):
    source = args.from_run.resolve()
    if archived is None or source == args.out or not source.is_relative_to(args.root/"accelerated"):
        raise ValueError("Select the original completed fit directory and a separate output")
    protocol = read(source/"protocol.json")
    old = dict(mode="run",folds=paths,plan=plan,epochs=args.epochs,seed=args.seed,
               legacy=digest(archived),scale=args.scale)
    if any(protocol.get(k)!=v for k,v in old.items()):
        raise ValueError("Source run differs from the frozen folds, original weights or seeds")
    caches = read(source/"cache-receipts.json")
    for name in ("proposal-train.npz","direct-train.npz"):
        if digest(source/name)!=caches[name]:
            raise ValueError(f"Source cache digest mismatch: {name}")
    weights = {"100k":archived}
    audit = {"100k":dict(path=str(archived),sha256=old["legacy"],status="verified prior completed fit")}
    for model,kind,width in (("1m","proposal",984),("direct_100k","direct",304),("direct_1m","direct",984)):
        capacity = "100k" if width==304 else "1m"
        directory = source/f"{kind}-{capacity}"
        cache = source/f"{kind}-train.npz"
        fit = read(directory/"fit.json")
        if fit["protocol"]!=dict(cache_sha256=caches[cache.name],kind=kind,width=width,seed=args.seed,epochs=args.epochs):
            raise ValueError(f"Fit configuration mismatch: {directory}")
        audit[model] = tensor.verify_fit(directory,cache,caches[cache.name])
        weights[model] = directory/"weights.npz"
        audit[model].update(path=str(weights[model]),sha256=digest(weights[model]),
                            optimizer_sha256=digest(directory/"resume.pt"),fit_sha256=digest(directory/"fit.json"),
                            resources=fit["resources"],training_s=sum(row["training_s"] for row in fit["history"]))
        event("verified_finished_fit",model=model,**audit[model])
    with np.load(source/"direct-train.npz",allow_pickle=False) as data:
        amplitude = float(data["amplitude_scale"])
    return weights,amplitude,dict(checkpoints=audit,caches=caches,
                                  source_protocol_sha256=digest(source/"protocol.json"))


def evaluate(memory, test, tensor, weights, amplitude, noise, wave):
    """Compute unchanged predictors, sharing packets only within one fixed state."""
    for name,path in weights.items():
        tensor.load(name,path)
    groups=defaultdict(dict)
    evaluations=0
    starts=perf_counter()
    for group,rows in test.items():
        t=perf_counter()
        prediction=defaultdict(dict)
        timing=defaultdict(dict)
        mechanisms=defaultdict(float)
        for tag,(_,state,h,_,rays,_) in rows.items():
            tr=perf_counter()
            prepared={mode:memory.prepare(state,mode) for mode in ("single","nearest","union")}
            mechanisms["retrieval_features_s"]+=perf_counter()-tr
            p=prepared["union"]
            scores=tensor.score(WIDTHS,p.features)
            scores["deterministic"]=p.features[:,-3]-2*p.features[:,-2]
            selections={mode:row.variants for mode,row in prepared.items()}
            for name,z in scores.items():
                for k in (4,8,16):
                    selections[f"{name}_{k}"]=p.variants[top_links(z,memory.links[p.variants],k)]
            # The measured online path only executes selected candidates. This
            # offline comparison must also execute the unbudgeted union anyway.
            all_variants=np.unique(np.concatenate(list(selections.values())))
            values,valid,wave_times=memory.waves(state,all_variants,wave)
            for k,v in wave_times.items():
                mechanisms[k]+=v
            native={str(key(r)) for r in rays}
            for model,pick in selections.items():
                index=np.searchsorted(all_variants,pick)
                mask=valid[index]
                hhat=aggregate(values[index[mask]],memory.links[pick[mask]],memory.shape,wave)
                prediction[model][tag]=hhat
                accepted={memory.keys[j] for j in pick[mask]}
                timing[model][tag]=dict(candidates=len(index),valid_families=len(accepted),
                                       native_raw_family_recall=len(accepted&native)/len(native) if native else None)
            x=direct_features(state)
            for capacity in WIDTHS:
                label=f"direct_{capacity}"
                out=tensor("score",name=np.asarray(label),x=x.reshape(-1,x.shape[-1]))["scores"]
                prediction[label][tag]=((out[:,:h.shape[-1]]+1j*out[:,h.shape[-1]:])*amplitude).reshape(h.shape)
            evaluations+=1
        target={tag:r[2] for tag,r in rows.items()}
        for model,label in prediction.items():
            score=evaluate_actions(target,label,noise)
            score["support"]=timing[model]
            groups[model][group]=score
        event("native_test_group",group=group,states=len(rows),wall_s=perf_counter()-t,physics=dict(mechanisms))
    summary={}
    for model,rows in groups.items():
        actions=[a for row in rows.values() for a in row["actions"].values()]
        summary[model]=dict(
            CSI_nmse=percentiles([a["nmse"] for a in actions]),
            delta_nmse=percentiles([a["delta_nmse"] for a in actions if a["delta_nmse"] is not None]),
            phase_rad_per_state_p95=percentiles([a["phase_rad"]["p95"] for a in actions if a["phase_rad"].get("n")]),
            action_phase_rad_per_state_p95=percentiles([a["action_phase_rad"]["p95"] for a in actions
                                                        if a["action_phase_rad"].get("n")]),
            native_regret=percentiles([r["regret_bits_per_s_Hz"] for r in rows.values()]),
            pairwise_preference=percentiles([r["pairwise_preference"]["mean"] for r in rows.values()
                                             if r["pairwise_preference"].get("n")]),
            top1_within_tolerance=float(np.mean([r["top1_within_tolerance"] for r in rows.values()])),
            by_group=rows)
    return dict(scope="Held-out frozen native CFR, shared fixed-state packets for comparison",
                states=evaluations,test_wall_s=perf_counter()-starts,models=summary,
                tensor_operations=dict(tensor.stats),tensor=tensor.info())


def comparison(memory, validation, tensor, archive_weights, args, wave):
    states=next(iter(validation.values()))
    state,truth=states["control"][1:3]
    checkpoint=archive_weights
    with np.load(checkpoint,allow_pickle=False) as saved:
        center,scale=saved["mean"],saved["scale"]
        model=Network([len(center),304,304,1],args.seed)
        for i,value in enumerate(model.parameters):
            value[:]=saved[f"param{i}"]
    tensor.load("parity",checkpoint)
    prepared=memory.prepare(state)
    original=memory.choices(state,"union")
    assert [id(memory.variants[i]) for i in prepared.variants]==[id(f) for f in original]
    x=np.stack([memory.features(state,f) for f in original])
    np.testing.assert_allclose(x,prepared.features,atol=2e-14,rtol=1e-13)
    t=perf_counter()
    ref_scores=model.forward((x-center)/scale)[0][:,0]
    legacy_forward=perf_counter()-t
    scores=tensor.score(["parity"],prepared.features)["parity"]
    np.testing.assert_allclose(scores,ref_scores,atol=2e-11,rtol=1e-10)
    t=perf_counter()
    baseline,old=memory.query(state,"union",policy="finite",budget=args.budget,
                              ranker=lambda z:model.forward((z-center)/scale)[0][:,0])
    legacy_query=perf_counter()-t
    prediction,timing=online_query(memory,state,tensor,budget=args.budget,name="parity",wave=wave)
    np.testing.assert_allclose(prediction,baseline,rtol=1e-8,atol=2e-12)
    assert timing.pop("support")==old.pop("allowed_support_keys")
    t=perf_counter()
    new=proposal_examples(memory,validation,"validation",wave)
    accelerated_samples=perf_counter()-t
    legacy_samples=None
    if args.check_supervision:
        t=perf_counter()
        old_samples=training_examples(memory,validation,False)
        legacy_samples=perf_counter()-t
        for (a,b),(_,_,x,y,_,_) in zip(new,old_samples,strict=True):
            np.testing.assert_allclose(a,x,rtol=1e-13,atol=2e-14)
            np.testing.assert_allclose(b,y,rtol=2e-8,atol=2e-12)
    t=perf_counter()
    native=complex_errors(baseline,truth)
    report=dict(original=old,original_wall_s=legacy_query,accelerated=timing,state_candidates=len(scores),
                original_score_s=legacy_forward,logit_max_error=float(np.max(abs(scores-ref_scores))),
                accelerated_validation_samples_s=accelerated_samples,original_validation_samples_s=legacy_samples,
                CSI_parity=complex_errors(prediction,baseline),against_native=native,
                native_metric_s=perf_counter()-t,tensor=tensor.info(),tensor_operations=dict(tensor.stats))
    event("parity",logit_max=report["logit_max_error"],CSI_nmse=report["CSI_parity"]["nmse"],
          original_s=legacy_query,accelerated_s=timing["total_s"])
    return report


def legal_batch(args, memory, tensor, weight, wave, validation, output=None):
    schedule=read_schedule()
    group,rows=next(iter(validation.items()))
    item=next(task["item"] for task in schedule["tasks"] if task["item"]["id"]==group and task["scale"]==args.scale)
    stage=perf_counter()
    scene=Scenes(BASE/"town-assets",args.scale)
    cfg=rows["control"][0]
    scene.vehicle.track=scene.track(item["route"],item["route_sha256"])
    world=BranchWorld(cfg,scene.vehicle)
    world.advance_to(max(0.,(item["tick"]-40)//10/10))
    snapshot=world.snapshot()
    shared=perf_counter()-stage
    tensor.load("batch",weight)
    bs=cfg["base_stations"][0]
    panel=bs["panels"][0]
    report={}
    for n in args.batch_sizes:
        receipt = output/f"legal-{n}.json" if output else None
        if receipt and receipt.exists():
            report[str(n)] = read(receipt)
            event("reuse_legal_benchmark",size=n,path=str(receipt))
            continue
        resources_before=tensor.info()
        counters=dict(tensor.stats)
        begin=perf_counter()
        cpu=process_time()
        mechanics=[]
        queries=[]
        steps=defaultdict(list)
        next_states=[]
        endpoints=set()
        for i in range(n):
            t=perf_counter()
            world.restore(snapshot)
            fraction=(i+1)/(n+1)
            command=constrained_target(cfg,bs["id"],panel["id"],[.001*fraction,0,0],[0,0,.0005*fraction])
            world.submit_many([command])
            state=world.advance_to(item["tick"]/100)
            if not all(p["completed"] for p in state["mechanics"]):
                raise ValueError("Benchmark action did not reach legal settled state")
            mechanics.append(perf_counter()-t)
            endpoints.add(np.asarray(state["tx_port_positions"]).tobytes())
            next_states.append(state)
            if len(next_states)==args.action_batch or i+1==n:
                actual=online_batch(memory,next_states,tensor,budget=args.budget,name="batch",wave=wave)
                for h,row in actual:
                    if h.dtype!=np.complex128 or not np.isfinite(h).all():
                        raise ValueError("Invalid complex128 live CSI")
                    queries.append(row["total_s"])
                    for key,val in row.items():
                        if key.endswith("_s"):
                            steps[key].append(val)
                next_states=[]
            if (i+1)%8==0 or i+1==n:
                event("legal_batch",size=n,done=i+1,wall_s=perf_counter()-begin)
        total=perf_counter()-begin
        host_cpu=process_time()-cpu
        resources_after=tensor.info()
        ops={k:v-counters.get(k,0.) for k,v in tensor.stats.items() if not k.startswith("info_")}
        report[str(n)]=dict(mechanics_s=percentiles(mechanics),query_s=percentiles(queries),total_s=total,
                            host_cpu_s=host_cpu,tensor_cpu_s=resources_after["process_cpu_s"]-resources_before["process_cpu_s"],
                            query_components={key:percentiles(vals) for key,vals in steps.items()},
                            tensor_operations=ops,tensor=resources_after,action_batch=args.action_batch,
                            actions_per_s=n/total,shared_history_s=shared,distinct_actual_TX_positions=len(endpoints))
        if receipt:
            atomic_json(receipt,report[str(n)])
    return report


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("run","benchmark","actions","finish"))
    cli.add_argument("--root",type=Path,default=RUN_ROOT)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--scale",choices=("reduced","full64"),default="full64")
    cli.add_argument("--torch-python",type=Path,default=Path("/root/anaconda3/envs/pointnet_gpu/bin/python"))
    cli.add_argument("--device",choices=("cpu","cuda:0"),required=True)
    cli.add_argument("--threads",type=int,default=4)
    cli.add_argument("--bvh-workers",type=int,default=2)
    cli.add_argument("--chunk-rows",type=int,default=65_536)
    cli.add_argument("--epochs",type=int,default=12)
    cli.add_argument("--seed",type=int,default=1337)
    cli.add_argument("--budget",type=int,default=8)
    cli.add_argument("--batch-sizes",type=int,nargs="+",default=[])
    cli.add_argument("--action-batch",type=int,default=4)
    cli.add_argument("--check-supervision",action="store_true")
    cli.add_argument("--from-run",type=Path,help="Read-only source of already completed fits for finish")
    a=cli.parse_args()
    if min(a.threads,a.bvh_workers,a.chunk_rows,a.epochs,a.budget,a.action_batch,*a.batch_sizes)<1:
        cli.error("Threads, chunks, epochs, and requested batches must be positive")
    if a.mode=="actions" and not a.batch_sizes:
        cli.error("Select action counts with --batch-sizes")
    if (a.mode=="finish") != (a.from_run is not None):
        cli.error("Use --from-run only with finish, and use a separate output directory")
    if a.mode=="finish" and not a.batch_sizes:
        a.batch_sizes=[1,8,32,128]
    if len(set(a.batch_sizes))!=len(a.batch_sizes):
        cli.error("Batch sizes must be unique")
    a.out=a.out.resolve()
    a.root=a.root.resolve()
    if not a.out.is_relative_to(a.root/"accelerated"):
        cli.error("Use a separate directory under the corpus's accelerated/ tree")
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/".lock").open("a") as lock, Tensor(a) as tensor:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        point=perf_counter()
        folds,hashes,plan=digest_folds(a)
        archived=legacy(a.root,hashes,plan,a)
        protocol=dict(folds=hashes,plan=plan,epochs=a.epochs,scale=a.scale,seed=a.seed,device=a.device,
                      chunk_rows=a.chunk_rows,action_batch=a.action_batch,batch_sizes=a.batch_sizes,budget=a.budget,
                      bvh_workers=a.bvh_workers,threads=a.threads,check_supervision=a.check_supervision,
                      mode=a.mode,legacy=digest(archived) if archived else None,
                      scripts={str(p.name):digest(p) for p in Path(__file__).parent.glob("nwt_accel*.py")})
        protocol["scripts"]["nwt_tensor.py"]=digest(Path(__file__).with_name("nwt_tensor.py"))
        if a.batch_sizes:
            protocol["scripts"]["nwt_mechanics_fast.py"]=digest(Path(__file__).with_name("nwt_mechanics_fast.py"))
        if a.mode=="finish":
            weights,amplitude,source=completed_fits(a,hashes,plan,archived,tensor)
            protocol["completed_fits"]=source
        receipt=a.out/"protocol.json"
        if receipt.is_file() and read(receipt)!=protocol:
            raise ValueError("Run protocol changed. Use a distinct output directory")
        atomic_json(receipt,protocol)
        result=a.out/"result.json"
        if result.is_file():
            print(result,flush=True)
            return
        event("tensor_ready",**tensor.info())
        train=read_fold(folds,hashes,plan,"train")
        validation=read_fold(folds,hashes,plan,"validation")
        memory=build(a,train)
        wave=tensor if a.device.startswith("cuda") or a.mode=="finish" else None
        try:
            if a.mode in ("benchmark","actions"):
                if archived is None:
                    raise ValueError("Parity benchmark requires a completed legacy 100K checkpoint")
                out=comparison(memory,validation,tensor,archived,a,wave) if a.mode=="benchmark" else {}
                if a.batch_sizes:
                    out["legal_actions"]=legal_batch(a,memory,tensor,archived,wave,validation)
            elif a.mode=="finish":
                # Publish test metrics before starting the live action benchmark.
                # A later interruption cannot discard the evaluated groups.
                evaluation=a.out/"independent-test.json"
                if evaluation.is_file():
                    out=read(evaluation)
                    event("reuse_independent_test",path=str(evaluation))
                else:
                    test=read_fold(folds,hashes,plan,"test")
                    out=evaluate(memory,test,tensor,weights,amplitude,read_schedule()["repeat_floor"],wave)
                    atomic_json(evaluation,out)
                out["legal_actions"]=legal_batch(a,memory,tensor,weights["1m"],wave,validation,a.out)
                out["checkpoints"]=source["checkpoints"]
            else:
                proposal,direct=prepare_cached(memory,train,validation,a.out,wave)
                weights={}
                for name,width in WIDTHS.items():
                    if name=="100k" and archived:
                        weights[name]=archived
                    else:
                        path=a.out/f"proposal-{name}"
                        tensor.fit(proposal,"proposal",width,a,path)
                        weights[name]=path/"weights.npz"
                    path=a.out/f"direct-{name}"
                    tensor.fit(direct,"direct",width,a,path)
                    weights[f"direct_{name}"]=path/"weights.npz"
                # Only now open the independent test fold.
                test=read_fold(folds,hashes,plan,"test")
                with np.load(direct,allow_pickle=False) as data:
                    amplitude=data["amplitude_scale"].item()
                out=evaluate(memory,test,tensor,weights,amplitude,read_schedule()["repeat_floor"],wave)
                if a.batch_sizes:
                    out["legal_actions"]=legal_batch(a,memory,tensor,weights["1m"],wave,validation)
                out["checkpoints"]={name:dict(path=str(path),sha256=digest(path)) for name,path in weights.items()}
            out.update(total_wall_s=perf_counter()-point,host_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            atomic_json(result,out)
            print(result,flush=True)
        finally:
            memory.close()


if __name__=="__main__":
    main()
