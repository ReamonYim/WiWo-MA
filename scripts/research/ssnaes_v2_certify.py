"""Keep raw and independently certified cross-action fields, including unresolved records."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn4_city import digest, read, write_json
from dcn_data import Planes
from nwt_native_support import ACTOR_PREFIX
from nwt_reference_convergence import load_solve
from pnwo_dynamic_dataset import DEFAULT_HIT
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import keyed_rows, reconstruct
from ssnaes_v2_data import OUT, locations
from wiwo_ma.platform.config import frequency_offsets

C0 = 299792458.
GROUPS = ("los", "static_first", "static_higher", "actor_first", "actor_higher")
TERMS = ("matched_extra_records", "matched_single_field_error", "unresolved_raw", "negative_certified_only")


def component(chain):
    order = len(chain)
    actor = any(s[0].startswith(ACTOR_PREFIX) for s in chain)
    return (3 if order==1 else 4) if actor else min(order,2)


def energy(x):
    return float(np.sum(abs(x)**2,dtype=np.float64))


def powers(fields):
    fields = np.asarray(fields)
    diagonal = np.array([energy(z) for z in fields])
    total = energy(fields.sum(0))
    return dict(diagonal=diagonal,total=total,coherent_cross=total-diagonal.sum())


def cfr(c,tau,f):
    return c*np.exp(-2j*np.pi*tau*f)


def raw_frame(where):
    receipt = read(where/"receipt.json")
    config,y,table = load_solve(where,receipt)
    return config,y[:,0],keyed_rows(table),digest(where/"receipt.json")


def certified_modes(keys, solutions, planes):
    identities={}
    aliases={}
    for key in keys:
        if key not in solutions:
            continue
        link, chain = key
        path = solutions[key]
        plane = tuple(planes.key(name, number) for name,number,_ in chain)
        if None in plane:
            raise ValueError(f"Degenerate independently solved plane: {key}")
        tag=(link,plane)
        if tag in identities:
            hit = solutions[identities[tag]]
            same = (np.allclose(hit["positions"],path["positions"],atol=1e-6,rtol=0.)
                    and np.allclose(hit["materials"],path["materials"],atol=1e-10,rtol=0.))
            if not same:
                tag=(link,plane,key[1])
        identities.setdefault(tag,key)
        aliases[key]=tag
    return identities, aliases


def assess(raw, rows, modes, solutions, aliases, f):
    terms=np.zeros((len(TERMS),*raw.shape),np.complex128)
    raw_component=np.zeros((len(GROUPS),*raw.shape),np.complex128)
    all_fields={}
    correspondence={}
    unknown = np.zeros((2,*raw.shape[:2]),bool)
    for key, records in rows.items():
        u,_,tx=key[0]
        which=component(key[1])
        values=np.stack([cfr(c,tau,f) for _,tau,c,*_ in records])
        raw_component[which,u,tx]+=values.sum(0)
        match=[]
        path=solutions.get(key)
        if path is not None:
            position=path["positions"][1:-1]
            for i,(vertex,tau,_,*_) in enumerate(records):
                distance=float(np.linalg.norm(position-vertex,axis=-1).max(initial=0.))
                if distance<=.008 and abs(path["length"]-tau*C0)<=.0002:
                    match.append((distance,i))
        okay={i for _,i in match}
        unmatched=[j for j in range(len(records)) if j not in okay]
        if unmatched:
            terms[2,u,tx]+=values[unmatched].sum(0)
            unknown[int(which>=3),u,tx]=True
        if match:
            tag=aliases[key]
            all_fields.setdefault(tag,[]).extend((d,values[i]) for d,i in match)
        correspondence[key]=(len(records),[i for _,i in match])
    built=np.zeros_like(raw,dtype=np.complex128)
    for tag,(_,u,tx,p) in modes.items():
        built[u,tx]+=p
        matched=sorted(all_fields.get(tag,[]),key=lambda row:row[0])
        if matched:
            terms[1,u,tx]+=matched[0][1]-p
            if len(matched)>1:
                terms[0,u,tx]+=np.sum([v for _,v in matched[1:]],axis=0)
        else:
            terms[3,u,tx]-=p
    measured=sum(raw_component)
    np.testing.assert_allclose(terms.sum(0),measured-built,rtol=2e-8,atol=1e-13)
    return terms,raw_component,unknown,correspondence


def event_increment(a,b,shape):
    output=np.zeros((3,*shape),np.complex128)
    for tag in a.keys()|b.keys():
        _,u,tx,_=(b if tag in b else a)[tag]
        if tag in b and tag in a:
            output[0,u,tx]+=b[tag][-1]-a[tag][-1]
        elif tag in b:
            output[1,u,tx]+=b[tag][-1]
        else:
            output[2,u,tx]-=a[tag][-1]
    return output


def one(out, identity, *, archive=OUT):
    out.mkdir(exist_ok=True,parents=True)
    result=out/f"{identity}.json"
    if result.exists():
        assert digest(result.with_suffix(".npz"))==read(result)["array_sha256"]
        return
    trail=archive/"plans"/f"{identity}.json"
    plan=read(trail)
    files=locations(archive,identity)
    count=len(plan["frames"])
    census=[i for i,t in enumerate(plan["frames"]) if t["budget200"]]
    cfg=read(files["000-100000"]/"native-config.json")
    offsets=frequency_offsets(cfg)
    pool=set()
    for budget, indices in ((100000,range(count)),(200000,census)):
        for i in indices:
            pool.update(raw_frame(files[f"{i:03d}-{budget}"])[2])
    keys=sorted(pool)
    key_index={key:i for i,key in enumerate(keys)}
    planes=Planes(cfg)
    geom=Mesh(cfg,FirstHit(DEFAULT_HIT),"full64")
    started=perf_counter()
    observed=[]
    raw100=[]
    raw200=[]
    raw_parts=[]
    certified=[]
    cert_support=[]
    unknown=[]
    terms100=[]
    budget_terms=[]
    birth_fields=[]
    ray_dir=out/f"{identity}-rays"
    ray_dir.mkdir(exist_ok=True)
    meta=[]
    previous=None
    for i,frame in enumerate(plan["frames"]):
        _,raw,raw_rows,receipt=raw_frame(files[f"{i:03d}-100000"])
        live=frame["physical"]
        solved=reconstruct(keys,live,cfg,planes.catalog,geom,offsets)
        identity_map, aliases=certified_modes(keys,solved,planes)
        field=np.zeros((len(GROUPS),*raw.shape),np.complex128)
        support=np.zeros((len(GROUPS),*raw.shape[:2]),bool)
        modes={}
        for alias,key in identity_map.items():
            u,_,tx=key[0]
            chain=key[1]
            p=solved[key]
            which=component(chain)
            y=cfr(p["coeff"],p["length"]/C0,offsets)
            field[which,u,tx]+=y
            support[which,u,tx]=True
            modes[alias]=(which,u,tx,y)
        tr,pieces,mask,native=assess(raw,raw_rows,modes,solved,aliases,offsets)
        if i in census:
            other=raw_frame(files[f"{i:03d}-200000"])
            bterms,bparts,bmask,bnative=assess(other[1],other[2],modes,solved,aliases,offsets)
            raw200.append(other[1])
            budget_terms.append(bterms.astype(np.complex64))
            comparison=dict(CSI_NMSE=energy(other[1]-raw)/max(energy(raw),1e-30),
                            raw_200_sha256=other[3])
        else:
            bnative={}
            comparison=None
        # Rows use ordered sequence identifiers shared across all sampled actions.
        # Store per-frame geometry even when the same physical point also
        # belongs to a coplanar neighboring triangle.
        state_rows=[]
        for k,p in solved.items():
            order=len(k[1])
            area=np.zeros((5,3))
            area[:order+2]=p["positions"]
            jones=np.zeros((3,2),np.complex128)
            jones[:order]=p["jones"]
            material=np.zeros((3,4))
            material[:order]=p["materials"]
            alias=identity_map[aliases[k]]
            state_rows.append((key_index[k],key_index[alias],area,material,jones,p["length"],p["coeff"],p["law_max"]))
        xs=list(zip(*state_rows,strict=True))
        ray=ray_dir/f"{i:03d}.npz"
        interim=ray.with_name(f".{ray.name}")
        with interim.open("wb") as stream:
            np.savez_compressed(stream,ray_key=xs[0],ray_group=xs[1],points=xs[2],materials=xs[3],
                jones_local_diag=xs[4],length_m=xs[5],complex_carrier_gain=xs[6],reflection_residual=xs[7])
        interim.replace(ray)
        correspond=[[key_index[k],*native.get(k,(0,[])),*bnative.get(k,(0,[]))]
                    for k in (native.keys()|bnative.keys())]
        near=0 if previous is None else float(np.linalg.norm(np.asarray(live["tx_port_positions"])-np.asarray(
            plan["frames"][i-1]["physical"]["tx_port_positions"]),axis=-1).max())
        one=dict(tick=frame["tick"],role=frame["role"],raw_100_sha256=receipt,
                 independent_modes=len(modes),candidate_admitted=len(solved),candidate_total=len(keys),
                 component_modes=np.bincount([v[0] for v in modes.values()],minlength=5),
                 matched_raw_rows=sum(len(v[1]) for v in native.values()),raw_rows=sum(v[0] for v in native.values()),
                 unmatched_raw_rows=sum(v[0]-len(v[1]) for v in native.values()),raw_record_index=correspond,
                 energy=energy(raw),certified_energy=energy(field.sum(0)),actor_coverage_link_count=int(support[3:].any(0).sum()),
                 budget=comparison,terms100=powers(tr),step_shift_m=near,rays_sha256=digest(ray),
                 raw_export_closure_NMSE=energy(pieces.sum(0)-raw)/max(energy(raw),1.e-30))
        if previous is not None:
            increments=event_increment(previous,modes,raw.shape)
            birth_fields.append(increments.astype(np.complex64))
            one.update(physical_delta=powers(increments),raw_delta=energy(raw-raw100[-1]),
                       raw_minus_certified_delta=powers(tr-terms100[-1]))
        meta.append(one)
        raw100.append(raw)
        raw_parts.append(pieces.astype(np.complex64))
        certified.append(field.astype(np.complex64))
        cert_support.append(support)
        unknown.append(mask)
        terms100.append(tr.astype(np.complex64))
        previous=modes
        observed.append(frame["tick"])
        print(identity,i,len(modes),one["unmatched_raw_rows"],flush=True)
    raw100=np.stack(raw100)
    terms100=np.stack(terms100)
    paired=[]
    for ix, (k,j) in enumerate(zip(census,census[1:])):
        iy=ix+1
        d100=raw100[j]-raw100[k]
        d200=raw200[iy]-raw200[ix]
        error=(budget_terms[iy]-budget_terms[ix])-(terms100[j]-terms100[k])
        paired.append(dict(from_index=k,to_index=j,raw100_delta_energy=energy(d100),
            budget_disagreement_NMSE=energy(d200-d100)/max(energy(d100),1e-30),term_budget_delta=powers(error),
            term_closure_error=energy(error.sum(0)-(d200-d100))))
    binary=result.with_suffix(".npz")
    tmp=binary.with_name(f".{binary.name}")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,raw100=raw100,certified=certified,raw_components=raw_parts,
            certified_coverage=cert_support,unresolved_links=unknown,terms100=terms100,
            budget_indices=np.array(census),raw200=raw200,terms200=budget_terms,ticks=observed,
            delta_cert_components=birth_fields)
    tmp.replace(binary)
    write_json(result,dict(identity=identity,split=plan["split"],plan_sha256=digest(trail),keys=keys,
        shape=raw100.shape,components=GROUPS,term_order=TERMS,frames=meta,budget_transitions=paired,
        array_sha256=digest(binary),seconds=perf_counter()-started,
        scope="Independent finite common candidate field. Covered path components only. Original records and unresolved coherent sums retained independently.",
        correspondence="Primitive plus ordered stationary geometry, 8 mm vertex and 0.2 mm length, sensitivity accounting only. Certified alias uses 1e-6 m actual stationarity equivalence and equal material.",
        jones="Local s/p Jones diagonal per interaction. Ordered points and frozen endpoint orientations define the intervening basis rotations."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    one(args.out/"certified",args.id,archive=args.out)


if __name__=="__main__":
    main()
