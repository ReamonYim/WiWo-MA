"""Multi-anchor retrieval, physical verification, and a learned candidate ranker."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from scipy.constants import c

from nwt_native_results import complex_errors, evaluate_actions, frame
from nwt_transport_study import SceneSupport, basis_fields
from wiwo_ma.neural_sim.geometry import image_path
from wiwo_ma.neural_sim.model import Network
from wiwo_ma.neural_sim.wave import propagation, unit
from wiwo_ma.neural_sim_v2.town import TownWorld, Vehicle
from wiwo_ma.neural_sim_v2.train import percentiles
from wiwo_ma.neural_sim_v3.analysis import Ray
from wiwo_ma.neural_sim_v3.protocol import town_config
from wiwo_ma.platform.config import ROOT, fingerprint
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.polarized_paths import reconstruct_cfr


def read_v_rows(tables):
    values=[]
    for chunk in tables:
        objects=json.loads(str(chunk["object_map_json"]))
        for i,(u,r,t) in enumerate(zip(chunk["user"],chunk["rx_element"],chunk["tx_port"])):
            port=tuple(map(int,(u,r,t)))
            types=chunk["interaction_types"][i]
            active=types!=0
            hits=tuple((int(k),objects[str(int(o))]) for k,o in zip(types[active],chunk["object_ids"][i][active]))
            vertices=np.vstack((chunk["source_positions"][i],chunk["vertices"][i][active],chunk["target_positions"][i]))
            values.append(Ray((port,hits),vertices.astype(float),tuple(map(int,chunk["primitive_ids"][i][active])),
                              {port:(complex(chunk["coefficient"][i]),float(chunk["delay_s"][i]))}))
    return values


def native_groups(paths,split):
    result={}
    plans=set()
    for folder in paths:
        run=json.loads((folder/"run.json").read_text())
        if run.get("status")!="completed" or run.get("split")!=split:
            raise ValueError(f"Unfinished or wrong-fold native shard: {folder}")
        with h5py.File(folder/"native.h5","r") as store:
            if (store.attrs.get("source")!="Original Sionna RT 2.2.0 CUDA" or
                    store.attrs.get("split")!=split or not store.attrs.get("complete") or
                    store.attrs.get("plan_sha256")!=run.get("plan_sha256")):
                raise ValueError("Require a complete original native CUDA shard and a matching frozen split")
            plans.add(run["plan_sha256"])
            for name,g in store.items():
                if name in result or not g.attrs.get("complete") or name not in run["groups"]:
                    raise ValueError(f"Duplicate or uncommitted group {name}")
                cfg=json.loads(g.attrs["config"])
                if cfg["radio"]["tx_polarization"]!="V" or cfg["radio"]["rx_polarization"]!="V":
                    raise ValueError("Production compact reader expects V/V spatial ports")
                if name.split("-")[0]!=split:
                    raise ValueError("Group IDs do not match the admitted holdout split")
                states={}
                for tag,node in g.items():
                    st=json.loads(node["physical_json"].asstr()[()])
                    h=node["H"][:]
                    if not (h.dtype==np.complex64 and np.isfinite(h).all() and st["configuration_sha256"]==fingerprint(cfg)):
                        raise ValueError("Unverified frame identity or channel")
                    rays=[]
                    if "path_tables" in node:
                        tables=[dict({k:v[()] for k,v in table.items()},**dict(table.attrs))
                                for table in node["path_tables"].values()]
                        np.testing.assert_allclose(reconstruct_cfr(tables,cfg),h,atol=2e-10,rtol=3e-5)
                        rays=read_v_rows(tables)
                    states[tag]=(cfg,st,h,node["frequency_offsets_hz"][:],rays,{})
                if "control" not in states or not states["control"][4]:
                    raise ValueError("Every memory group must retain original Control paths")
                result[name]=states
    if not result or len(plans)!=1:
        raise ValueError("Select shards from one frozen plan and scale")
    return result,plans.pop()


def compact_context(state):
    tx=np.asarray(state["tx_port_positions"])
    rx=np.asarray(state["rx_port_positions"])
    actor=state["actors"]
    cp=np.asarray(actor[0]["position_m"]) if actor else np.zeros(3)
    orient=np.asarray(state["tx_port_orientations_rad"]).mean(0)
    return np.r_[tx.mean(0)/10,rx.mean(0)/10,cp/10,orient,float(bool(actor))]


def key(ray):
    return ray.word,ray.primitives


@dataclass
class Family:
    identity: tuple
    group: str
    state: dict
    members: list
    faces: tuple
    anchor_context: np.ndarray
    power: float


class Memory:
    def __init__(self,anchors,vehicle):
        started=perf_counter()
        cfg,_,h,offsets,_,_=next(iter(anchors.values()))
        self.radio=cfg["radio"]
        self.propagation_mechanisms={k:v for k,v in cfg["rt"].items() if k not in ("seed","max_display_paths")}
        self.carrier=self.radio["carrier_hz"]
        self.shape=h.shape
        self.offsets=offsets
        self.scene=SceneSupport(cfg)
        self.vehicle=vehicle
        self.anchors=anchors
        self.polarization_counts={k:2 if self.radio[k+"_polarization"] in ("VH","cross") else 1 for k in ("tx","rx")}
        self.families=defaultdict(list)
        self.dropped=0
        for group,(other,state,_,off,rays,_) in anchors.items():
            requested={k:v for k,v in other["rt"].items() if k not in ("seed","max_display_paths")}
            if (other["radio"]!=self.radio or requested!=self.propagation_mechanisms or
                    other["scene"]!=cfg["scene"] or not np.array_equal(off,offsets)):
                raise ValueError("Memory anchors must share scene, polarization, solver profile and tones")
            local=defaultdict(list)
            for ray in rays:
                local[key(ray)].append(ray)
            for identity,members in local.items():
                rep=members[0]
                faces=tuple(self.scene.surface(n,p,x) if typ==1 else None for (typ,n),p,x in
                            zip(rep.word[1],rep.primitives,rep.points[1:-1]))
                if any(f is None for f in faces):
                    self.dropped+=len(members)
                    continue
                power=sum(abs(g)**2 for v in members for g,_ in v.terms.values())
                self.families[identity].append(Family(identity,group,state,members,faces,compact_context(state),power))
        self.initialization_s=perf_counter()-started

    def choices(self,state,mode,exclude=None):
        x=compact_context(state)
        near=sorted((float(np.linalg.norm(compact_context(a[1])-x)),g) for g,a in self.anchors.items() if g!=exclude)
        allowed={g for _,g in near[:(1 if mode=="single" else 2)]} if mode in ("single","nearest") else {g for _,g in near}
        candidates=[]
        for variants in self.families.values():
            subset=[f for f in variants if f.group in allowed]
            if not subset:
                continue
            if mode in ("single","nearest"):
                chosen=min(subset,key=lambda f:float(np.linalg.norm(x-f.anchor_context)))
            else:
                # Keep one complete packet from an actual anchor, avoiding an
                # incoherent union of the same repeated slots across anchors.
                chosen=min(subset,key=lambda f:(-len(f.members),float(np.linalg.norm(x-f.anchor_context))))
            candidates.append(chosen)
        return candidates

    def endpoints(self,state,family):
        u,r,t=family.identity[0][0]
        mapping=np.asarray(state["rx_port_map"])
        q=np.flatnonzero((mapping[:,0]==u)&(mapping[:,1]==r)&(mapping[:,2]==0))
        if len(q)!=1 or t*self.polarization_counts["tx"]>=len(state["tx_port_positions"]):
            raise ValueError("Memory/query port mapping differs")
        return np.asarray(state["tx_port_positions"])[t*self.polarization_counts["tx"]],np.asarray(state["rx_port_positions"])[q[0]]

    def features(self,state,family):
        tx,rx=self.endpoints(state,family)
        exemplar=family.members[0]
        middle=exemplar.points[1:-1]
        centered=(middle.mean(0) if len(middle) else (tx+rx)/2)
        actor=state["actors"]
        actor_delta=(np.asarray(actor[0]["position_m"])-centered)/10 if actor else np.zeros(3)
        velocity=np.asarray(actor[0]["velocity_m_s"])/15 if actor else np.zeros(3)
        angles=np.asarray(state["tx_port_orientations_rad"])[family.identity[0][0][2]*self.polarization_counts["tx"]]
        material=np.mean([f.material[:3] for f in family.faces],axis=0) if family.faces else np.zeros(3)
        return np.r_[(tx-exemplar.points[0])/10,(rx-exemplar.points[-1])/10,(rx-tx)/25,
                     actor_delta,velocity,angles,np.log1p(material),len(family.faces),
                     np.log1p(len(family.members)),exemplar.length/25,np.log(max(family.power,1e-30)),
                     np.linalg.norm(compact_context(state)-family.anchor_context),float(bool(actor))]

    def visible(self,points,state):
        if not self.scene.visible(points):
            return False
        return not any(self.vehicle.blocked(points[:-1],points[1:],a).any() for a in state["actors"])

    def execute(self,state,family,policy):
        """Return sparse updates. Each supported ray only touches its port block."""
        tx,rx=self.endpoints(state,family)
        if policy=="finite":
            points,valid=image_path(tx[None,:],rx[None,:],family.faces)
            points=np.concatenate(points,axis=0)
            if not valid[0] or not self.visible(points,state):
                return []
            legs=np.diff(points,axis=0)
            ports=list(family.members[0].terms)
            gains=basis_fields(state,ports,self.radio,legs,family.faces)
            values=gains[:,None]*propagation(np.linalg.norm(legs,axis=1).sum(),self.carrier,self.offsets)
            return [(tuple(np.asarray(ports).T),values)]
        updates=[]
        for ray in family.members:
            points=ray.points.copy()
            points[0],points[-1]=tx,rx
            if not self.visible(points,state):
                continue
            legs=np.diff(points,axis=0)
            length=np.linalg.norm(legs,axis=1).sum()
            shift=(length-ray.length)/c
            ports=list(ray.terms)
            old=np.array([ray.terms[p][0] for p in ports])
            delay=np.array([ray.terms[p][1] for p in ports])
            response=basis_fields(state,ports,self.radio,legs,family.faces)
            anchor=basis_fields(family.state,ports,self.radio,np.diff(ray.points,axis=0),family.faces)
            amp=old+np.vdot(anchor,old)/max(np.sum(abs(anchor)**2),1e-30)*(response-anchor)
            amp*=ray.length/length*np.exp(-2j*np.pi*self.carrier*shift)
            updates.append((tuple(np.asarray(ports).T),amp[:,None]*np.exp(-2j*np.pi*(delay[:,None]+shift)*self.offsets)))
        return updates

    def query(self,state,mode,*,policy="archive",budget=None,ranker=None,exclude=None):
        start=perf_counter()
        candidates=self.choices(state,mode,exclude)
        retrieval=perf_counter()-start
        scoring=perf_counter()
        if budget is not None and candidates:
            x=np.stack([self.features(state,f) for f in candidates])
            if ranker:
                scores=ranker(x)
            else:
                scores=x[:,-3]-2*x[:,-2]  # anchor coherent scale proxy, penalize pose/actor distance
            per_link=defaultdict(int)
            selected=[]
            for i in np.argsort(-scores,kind="stable"):
                candidate=candidates[int(i)]
                link=candidate.identity[0][0]
                if per_link[link]<budget:
                    selected.append(candidate)
                    per_link[link]+=1
            candidates=selected
        score_seconds=perf_counter()-scoring
        h=np.zeros(self.shape,np.complex128)
        valid_count=0
        accepted_members=0
        keys=[]
        execution=perf_counter()
        for candidate in candidates:
            updates=self.execute(state,candidate,policy)
            for idx,value in updates:
                h[idx]+=value
            valid_count+=bool(updates)
            accepted_members+=len(updates)
            if updates:
                keys.append(str(candidate.identity))
        return h,dict(retrieval_s=retrieval,scoring_s=score_seconds,execution_s=perf_counter()-execution,
                      total_s=perf_counter()-start,candidates=len(candidates),valid_families=valid_count,
                      accepted_raw_members=accepted_members,allowed_support_keys=keys)


def diagnostic(source,assets):
    anchor_names=("nominal_0","no_actor_0")
    hold=("nominal_1","nominal_2")
    states={tag:frame(source/tag) for tag in (*anchor_names,*hold)}
    memory=Memory({tag:states[tag] for tag in anchor_names},Vehicle(assets/"vehicle-receipt.json"))
    out=dict(scope="Original one-link diagnostics. No held-out labels enter the memory. No training or city generalization.",
             scope_ids=dict(control=anchor_names,query=hold),scene_start_s=memory.initialization_s,
             path_packets=len(memory.families),unsupported_original_entries=memory.dropped,
             identity="link plus ordered interaction objects/types and primitive sequence",
             multiplicity=[dict(key=str(k),anchors={x.group:describe(x.members) for x in v})
                           for k,v in memory.families.items()])
    reference={"control":states["nominal_0"][2],**{k:states[k][2] for k in hold}}
    baselines={}
    for label,mode,policy,k,blocked in (
            ("single","single","archive",None,"no_actor_0"),("nearest2","nearest","archive",None,None),
            ("union_archive","union","archive",None,None),("union_finite","union","finite",None,None),
            ("budget_2","union","archive",2,None),("budget_4","union","archive",4,None),
            ("budget_8","union","archive",8,None)):
        names={"control":"nominal_0",**{k:k for k in hold}}
        computed={tag:memory.query(states[n][1],mode,policy=policy,budget=k,exclude=blocked) for tag,n in names.items()}
        result=evaluate_actions(reference,{k:v[0] for k,v in computed.items()},1e-13)
        result["performance"]={k:v[1] for k,v in computed.items()}
        baselines[label]=result
    out["baselines"]=baselines
    out["query_only_batch"]={}
    for size in (8,32,128):
        samples=[memory.query(states[hold[i%len(hold)]][1],"union",budget=4)[1]["total_s"] for i in range(size)]
        out["query_only_batch"][str(size)]=dict(elapsed_s=sum(samples),throughput_Hz=size/sum(samples),
                scope="Repeated two archived poses, serial CPU queries, does not include mechanics")
    return out


def describe(rays):
    lengths=[r.length for r in rays]
    delays=[delay for r in rays for _,delay in r.terms.values()]
    points=np.stack([r.points for r in rays])
    dist=np.linalg.norm(points-points[0],axis=-1)
    return dict(count=len(rays),max_first_referenced_vertex_spread_m=float(dist.max()),
                length_span_m=max(lengths)-min(lengths),delay_span_s=max(delays)-min(delays),
                max_departure_difference_rad=float(np.max(np.arccos(np.clip(
                    unit(points[:,1]-points[:,0])@unit(points[0,1]-points[0,0]),-1,1)))))


def legal_batch(source,assets):
    vehicle=Vehicle(assets/"vehicle-receipt.json")
    memory=Memory({n:frame(source/n) for n in ("nominal_0","no_actor_0")},vehicle)
    cfg=town_config(assets)
    world=TownWorld(cfg,vehicle)
    world.advance_to(.1)
    snapshot=world.snapshot()
    values={}
    bs=cfg["base_stations"][0]
    panel=bs["panels"][0]
    for count in (8,32,128):
        elapsed=perf_counter()
        mechanical=[]
        queries=[]
        discovered=set()
        for i in range(count):
            start=perf_counter()
            world.restore(snapshot)
            shift=(i/(count-1)-.5)*.004
            rotation=np.deg2rad(.22*np.sin(i*.7))
            action=constrained_target(cfg,bs["id"],panel["id"],[shift,0,0],[0,0,rotation])
            world.submit_many([action])
            state=world.advance_to(.45)
            if not state["mechanics"][0]["completed"]:
                raise ValueError("Validation requires attained, not requested, antenna states")
            mechanical.append(perf_counter()-start)
            discovered.add(np.asarray(state["tx_port_positions"]).tobytes())
            _,query=memory.query(state,"union",budget=4)
            queries.append(query)
        wall=perf_counter()-elapsed
        values[str(count)]=dict(end_to_end_wall_s=wall,throughput_Hz=count/wall,
             distinct_actual_TX_positions=len(discovered),mechanics_s=percentiles(mechanical),
             query_s=percentiles([x["total_s"] for x in queries]))
    return dict(scope="Serial CPU exact branches of the actual one-link Town02 config; timing only",
                plot_times_s=dict(shared_state=.1,query=.45),scene_compile_s=memory.initialization_s,
                candidate_budgets_per_link=4,batches=values)


def training_examples(memory,groups,exclude):
    examples=[]
    for group,states in groups.items():
        for tag,(_,state,truth,_,rays,_) in states.items():
            if not rays:
                continue
            candidates=memory.choices(state,"union",group if exclude else None)
            if not candidates:
                continue
            features=np.stack([memory.features(state,f) for f in candidates])
            wanted={key(r) for r in rays}
            powers=np.array([max(f.power,1e-30) for f in candidates])
            hit=np.array([f.identity in wanted for f in candidates],float)
            if not hit.any():
                # Omitted supports are a coverage failure, not fabricated
                # positive labels for an unrelated member of this memory.
                continue
            # Execute compact candidates to compute coherent removal impact.
            # The full predicted field can destructively interfere with a
            # physically weak candidate, so native power is not the target.
            physical=[memory.execute(state,f,"finite") for f in candidates]
            base_state=states["control"][1]
            base_truth=states["control"][2]
            base_physical=[memory.execute(base_state,f,"finite") for f in candidates]
            residual=truth.astype(np.complex128)
            pair_residual=(truth-base_truth).astype(np.complex128)
            for current,control in zip(physical,base_physical,strict=True):
                for idx,q in current:
                    residual[idx]-=q
                    pair_residual[idx]-=q
                for idx,q in control:
                    pair_residual[idx]+=q
            norm=max(float(np.sum(abs(truth)**2)),1e-30)
            delta_norm=float(np.sum(abs(truth-base_truth)**2))
            removal=[]
            for current,control in zip(physical,base_physical,strict=True):
                change=sum(float(2*np.vdot(residual[idx],q).real+np.vdot(q,q).real) for idx,q in current)/norm
                if delta_norm>1e-8*norm:
                    if current and control:
                        idx,query=current[0]
                        q=query-control[0][1]
                    elif current:
                        idx,q=current[0]
                    elif control:
                        idx,old=control[0]
                        q=-old
                    else:
                        idx,q=(slice(0,0),),np.zeros(0)
                    if q.size:
                        change+=float(2*np.vdot(pair_residual[idx],q).real+np.vdot(q,q).real)/delta_norm
                removal.append(change)
            removal=np.asarray(removal)
            w=hit*(1+np.log1p(np.maximum(removal,0)*100))+1e-7*powers/max(powers)
            examples.append((group,tag,features,w/w.sum(),truth,state))
    if not examples:
        raise ValueError("No native path-supervised examples for this split")
    return examples


def fit(args):
    train,train_plan=native_groups(args.train,"train")
    validation,val_plan=native_groups(args.validation,"validation")
    if train_plan!=val_plan or len(train)<2:
        raise ValueError("Use one frozen corpus, train and validation split, and multiple training groups")
    memory=Memory({g:x["control"] for g,x in train.items()},Vehicle(args.assets/"vehicle-receipt.json"))
    a=training_examples(memory,train,True)
    b=training_examples(memory,validation,False)
    stack=np.concatenate([row[2] for row in a])
    center,scale=stack.mean(0),np.maximum(stack.std(0),1e-6)
    width=304 if args.capacity=="100k" else 984
    net=Network([stack.shape[1],width,width,1],args.seed)
    rng=np.random.default_rng(args.seed)
    def score(examples):
        values=[]
        for _,_,x,y,_,_ in examples:
            logits=net.forward((x-center)/scale)[0][:,0]
            logp=logits-np.logaddexp.reduce(logits)
            values.append(-np.sum(logp*y))
        return float(np.mean(values))
    best=None
    history=[]
    begin=perf_counter()
    for ep in range(args.epochs):
        for index in rng.permutation(len(a)):
            _,_,x,y,_,_=a[index]
            logits,cache=net.forward((x-center)/scale)
            z=logits[:,0]
            p=np.exp(z-np.logaddexp.reduce(z))
            net.update(cache,(p-y)[:,None],1e-3)
        loss=score(b)
        history.append(loss)
        if best is None or loss<best[0]:
            best=(loss,[x.copy() for x in net.parameters])
    for target,origin in zip(net.parameters,best[1],strict=True):
        target[:]=origin
    ranker=lambda x:net.forward((x-center)/scale)[0][:,0]
    metrics={}
    for k in (4,8,16):
        baseline,learned=[],[]
        for _,_,_,_,truth,state in b:
            p,_=memory.query(state,"union",policy="finite",budget=k)
            q,_=memory.query(state,"union",policy="finite",budget=k,ranker=ranker)
            baseline.append(complex_errors(p,truth)["nmse"])
            learned.append(complex_errors(q,truth)["nmse"])
        metrics[str(k)]=dict(deterministic=percentiles(baseline),neural=percentiles(learned))
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/"proposal.npz",mean=center,scale=scale,
                        **{f"param{i}":p for i,p in enumerate(net.parameters)})
    with (args.out/"receipt.json").open("x") as stream:
        json.dump(dict(scope="Native train/validation only. Validation is for model selection.",
             training_groups=len(train),validation_groups=len(validation),split_plan_sha256=train_plan,
             train_group_ids=sorted(train),validation_group_ids=sorted(validation),
             train_samples=len(a),validation_samples=len(b),training_wall_s=perf_counter()-begin,
             parameters=sum(x.size for x in net.parameters),width=width,seed=args.seed,val_cross_entropy=history,
             matched_candidate_budgets=metrics),stream,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    d=sub.add_parser("diagnostic")
    d.add_argument("--source",type=Path,required=True)
    d.add_argument("--out",type=Path,required=True)
    q=sub.add_parser("benchmark")
    q.add_argument("--source",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True)
    f=sub.add_parser("fit")
    for key_ in ("train","validation"):
        f.add_argument("--"+key_,type=Path,nargs="+",required=True)
    f.add_argument("--epochs",type=int,default=12)
    f.add_argument("--seed",type=int,default=1337)
    f.add_argument("--capacity",choices=("100k","1m"),default="100k")
    f.add_argument("--out",type=Path,required=True)
    for item in (d,f,q):
        item.add_argument("--assets",type=Path,default=ROOT/"artifacts/neural_sim_v3/town-assets")
    args=p.parse_args()
    if args.mode=="fit":
        if args.epochs<=0:
            p.error("Positive training epoch count required")
        fit(args)
    else:
        result=(diagnostic if args.mode=="diagnostic" else legal_batch)(args.source,args.assets)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
