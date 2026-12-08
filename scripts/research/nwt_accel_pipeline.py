"""Shared native fold preparation, coherent supervision and timed query helpers."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter, process_time

import numpy as np

from nwt_accel_physics import aggregate, top_links
from nwt_proposal import key
from nwt_proposal_eval import direct_features
from nwt_tensor import receive, send

HERE = Path(__file__).resolve().parent


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def event(stage, **kwargs):
    print(json.dumps(dict(stage=stage, **kwargs), allow_nan=False), flush=True)


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_npz(path, arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(path)


class Tensor:
    def __init__(self, args):
        self.command = [str(args.torch_python), str(HERE/"nwt_tensor.py"), "--device", args.device,
                        "--threads", str(args.threads), "--chunk-rows", str(args.chunk_rows)]
        self.environment = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
                                PYTHONUNBUFFERED="1")
        self.child = None
        self.stats = defaultdict(float)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()

    def stop(self):
        if self.child:
            self.child.stdin.close()
            self.child.stdout.close()
            self.child.wait()
            self.child = None

    def fit(self, cache, kind, width, args, target):
        self.stop()
        command = [*self.command, "fit", "--kind", kind, "--width", str(width),
                   "--cache", str(cache), "--cache-sha256", digest(cache), "--out", str(target),
                   "--epochs", str(args.epochs), "--seed", str(args.seed)]
        subprocess.run(command, env=self.environment, check=True)

    def verify_fit(self, folder, cache, sha):
        args = [*self.command[:2],"--device","cpu","--threads",self.command[5],"verify-fit",
                "--folder",str(folder),"--cache",str(cache),"--cache-sha256",sha]
        return json.loads(subprocess.check_output(args,env=self.environment,text=True))

    def __call__(self, command, **values):
        if not self.child:
            self.child = subprocess.Popen([*self.command,"serve"],env=self.environment,
                                          stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        begin = perf_counter()
        send(self.child.stdin, dict(command=np.asarray(command), **values))
        output = receive(self.child.stdout)
        if output is None:
            code = self.child.wait()
            raise RuntimeError(f"PyTorch worker stopped during {command} with exit code {code}")
        elapsed = perf_counter()-begin
        self.stats[f"{command}_wall_s"] += elapsed
        worker = output.pop("device_s").item()
        self.stats[f"{command}_worker_wall_s"] += worker
        self.stats[f"{command}_roundtrip_overhead_s"] += max(0.,elapsed-worker)
        for key in ("h2d_s","compute_s","d2h_s","cuda_sync_wall_s","h2d_bytes","d2h_bytes"):
            self.stats[f"{command}_{key}"] += output.pop(key).item()
        self.stats[f"{command}_calls"] += 1
        return output

    def load(self, name, file):
        self("load",name=np.asarray(name), path=np.asarray(str(file)))

    def score(self, names, features):
        if not len(features):
            return {name:np.empty(0) for name in names}
        return {name:self("score",name=np.asarray(name),x=features)["scores"][:,0] for name in names}

    def info(self):
        return json.loads(self("info")["resources"].item())


def sample_target(memory, state, truth, rays, base_state, base_truth, prepared, base_cache, wave):
    """Keep omitted native rows and exact original coherent-removal supervision semantics."""
    pick = prepared.variants
    if not len(pick) or not rays:
        return None
    wanted = {str(key(ray)) for ray in rays}
    hit = np.array([memory.keys[idx] in wanted for idx in pick])
    if not hit.any():
        return None
    q, qmask, timing = memory.waves(state,pick,wave)
    if state is base_state:
        base_cache.values[pick],base_cache.ready[pick] = q,True
    missing = pick[~base_cache.ready[pick]]
    if len(missing):
        base_cache.values[missing],_,base_timing = memory.waves(base_state,missing,wave)
        base_cache.ready[missing] = True
        for k,v in base_timing.items():
            timing[k] += v

    control = base_cache.values[pick]
    diff = q-control
    link = memory.links[pick]
    # Preserve the legacy accumulation order, including float32 label subtraction.
    residual = truth.astype(np.complex128).reshape(-1,truth.shape[-1])
    delta = truth-base_truth
    paired = delta.astype(np.complex128).reshape(residual.shape)
    np.add.at(residual,link,-q)
    np.add.at(paired,link,-diff)
    norm = max(float(np.sum(abs(truth)**2)),1e-30)
    delta_norm = float(np.sum(abs(delta)**2))
    impact = (2*np.sum((residual[link].conj()*q).real,axis=1)+np.sum(abs(q)**2,axis=1))/norm
    if delta_norm > 1e-8*norm:
        impact += (2*np.sum((paired[link].conj()*diff).real,axis=1)+np.sum(abs(diff)**2,axis=1))/delta_norm
    powers = np.exp(memory.power_feature[pick])
    w = hit*(1+np.log1p(np.maximum(impact,0)*100))+1e-7*powers/powers.max()
    timing["valid_candidates"] = int(qmask.sum())
    return w/w.sum(), timing


@dataclass
class ControlCache:
    values: np.ndarray
    ready: np.ndarray


def proposal_examples(memory, rows, fold, wave=None):
    result = []
    for group, states in rows.items():
        start = perf_counter()
        cache = ControlCache(np.empty((len(memory.variants),memory.shape[-1]),np.complex128),
                             np.zeros(len(memory.variants),bool))
        base, base_truth = states["control"][1:3]
        counts=0
        times=defaultdict(float)
        for name,(_,state,truth,_,rays,_) in states.items():
            if not rays:
                continue
            t=perf_counter()
            prepared = memory.prepare(state,exclude=group if fold=="train" else None)
            times["retrieval_features_s"] += perf_counter()-t
            sample = sample_target(memory,state,truth,rays,base,base_truth,prepared,cache,wave)
            if sample is not None:
                weights, stats = sample
                result.append((prepared.features,weights))
                counts += 1
                for k,v in stats.items():
                    times[k] += v
                times["candidate_rows"] += len(weights)
        event("proposal_samples",fold=fold,group=group,supervised_states=counts,wall_s=perf_counter()-start,**times)
    if not result:
        raise ValueError(f"No usable native proposal samples in {fold}")
    return result


def flatten(examples):
    x,y = zip(*examples,strict=True)
    return np.concatenate(x), np.concatenate(y), np.r_[0,np.cumsum([len(row) for row in x])]


def prepare_cached(memory, train, validation, dest, wave=None):
    target, direct = dest/"proposal-train.npz", dest/"direct-train.npz"
    receipts = dest/"cache-receipts.json"
    if receipts.is_file():
        checked = json.loads(receipts.read_text())
        if checked != {path.name:digest(path) for path in (target,direct)}:
            raise ValueError("Training cache digest mismatch")
        event("reuse_training_cache",cache=str(dest))
        return target,direct
    folds={"train":train,"validation":validation}
    start=perf_counter()
    proposal={k:flatten(proposal_examples(memory,rows,k,wave)) for k,rows in folds.items()}
    train_x=proposal["train"][0]
    mean,scale=train_x.mean(0),np.maximum(train_x.std(0),1e-6)
    values=dict(mean=mean,scale=scale)
    for name,(x,y,bound) in proposal.items():
        values.update({f"{name}_x":(x-mean)/scale,f"{name}_y":y,f"{name}_bounds":bound})
    atomic_npz(target,values)
    event("proposal_cache",wall_s=perf_counter()-start,bytes=target.stat().st_size)

    start=perf_counter()
    direct_folds={fold:[] for fold in folds}
    powers=[]
    for fold,groups in folds.items():
        for states in groups.values():
            for _,state,h,_,_,_ in states.values():
                geometry=direct_features(state)
                y=h[:,0].reshape(-1,h.shape[-1])
                direct_folds[fold].append((geometry.reshape(-1,geometry.shape[-1]),y))
                if fold=="train":
                    powers.append(np.mean(abs(y)**2))
    norm=np.sqrt(np.mean(powers))
    if not np.isfinite(norm) or norm==0:
        raise ValueError("Training set has no complex power")
    out=dict(mean=np.asarray(0.),scale=np.asarray(1.),amplitude_scale=np.asarray(norm))
    for fold,pairs in direct_folds.items():
        x,y,bound=flatten(pairs)
        out.update({f"{fold}_x":x,f"{fold}_y":np.concatenate((y.real,y.imag),axis=-1)/norm,f"{fold}_bounds":bound})
    atomic_npz(direct,out)
    atomic_json(receipts,{path.name:digest(path) for path in (target,direct)})
    event("direct_cache",wall_s=perf_counter()-start,bytes=direct.stat().st_size)
    return target,direct


def online_batch(memory, states, tensor, *, budget=8, name=None, wave=None):
    if not states:
        return []
    prepared=[]
    times=[]
    for state in states:
        start=perf_counter()
        prepared.append(memory.prepare(state))
        times.append(perf_counter()-start)
    t=perf_counter()
    merged=np.concatenate([row.features for row in prepared])
    scores=tensor.score([name],merged)[name] if name else merged[:,-3]-2*merged[:,-2]
    partitions=np.split(scores,np.cumsum([len(row.features) for row in prepared[:-1]]))
    shared_scoring=(perf_counter()-t)/len(states)
    results=[]
    packets=defaultdict(list)
    channels=[]
    shape=(len(states),*memory.shape)
    link_count=int(np.prod(memory.shape[:-1]))
    for state,p,s,retrieval in zip(states,prepared,partitions,times,strict=True):
        start=perf_counter()
        selected=top_links(s,memory.links[p.variants],budget)
        scoring=shared_scoring+perf_counter()-start
        chosen=p.variants[selected]
        cpu = process_time()
        if wave is None:
            values,valid,physical=memory.waves(state,chosen)
            t=perf_counter()
            channels.append(aggregate(values[valid],memory.links[chosen[valid]],memory.shape))
            physical["synthesis_s"]=perf_counter()-t
        else:
            rows,valid,physical=memory.wave_packets(state,chosen)
            for i,operands in rows:
                packet=dict(**operands,links=memory.links[chosen[i]]+len(results)*link_count)
                packets[operands["legs"].shape[1]].append(packet)
        results.append(dict(retrieval_features_s=retrieval,scoring_s=scoring,
                            **{k:v for k,v in physical.items() if k!="total_s"},
                            physics_host_cpu_s=process_time()-cpu,
                            total_s=perf_counter()-start+retrieval+shared_scoring,
                            candidates=len(chosen),valid_families=int(valid.sum()),
                            support=[memory.keys[i] for i in chosen[valid]]))
    if wave is not None:
        start=perf_counter()
        values=dict(shape=np.asarray(shape),carrier=np.asarray(memory.carrier,dtype=np.float64),
                    offsets=np.asarray(memory.offsets,dtype=np.float64),packet_count=np.asarray(len(packets)))
        for i,rows in enumerate(packets.values()):
            values.update({f"{i}_{key}":np.concatenate([row[key] for row in rows]) for key in rows[0]})
        channels=wave("wave-batch",**values)["H"]
        elapsed=(perf_counter()-start)/len(states)
        for row in results:
            row["batch_wave_and_synthesis_share_s"]=elapsed
            row["total_s"]+=elapsed
    return list(zip(channels,results,strict=True))


def online_query(memory, state, tensor, *, budget=8, name=None, wave=None):
    return online_batch(memory,[state],tensor,budget=budget,name=name,wave=wave)[0]
