"""Cross-action finite-face certification with unresolved raw paths retained."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn4_city import read, write_json
from nwt_native_support import ACTOR_PREFIX, SpecularFaces
from nwt_reference_convergence import load_solve
from pnwo_dynamic_corpus import ASSETS
from pnwo_dynamic_dataset import DEFAULT_HIT
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import keyed_rows, reconstruct
from ssnaes_domain import OUT
from ssnaes_pack import files
from wiwo_ma.platform.config import frequency_offsets


def en(h):
    return (abs(h)**2).sum(axis=(-1,-2,-3))


def evaluate(out):
    start=perf_counter()
    target=out/"cross-action-reference.json"
    if target.exists():
        raise FileExistsError(target)
    label="episode-15"
    which=files(out,label)
    plan=read(out/"plans"/f"{label}.json")
    groups={
        "counterfactual_same_actor_at_final_time":[(f"branch-{i:02d}",r) for i,r in enumerate(plan["branches"])],
        "continuation_near_vehicle_event":[(f"step-{i:03d}",plan["frames"][i]) for i in (32,40,48,56)],
    }
    evidence={}
    mesh=catalog=None
    for identity, cases in groups.items():
        rows=[]
        union=set()
        for name,frame in cases:
            p=which[name]
            cfg,csi,paths=load_solve(p,read(p/"receipt.json"))
            original=keyed_rows(paths)
            union.update(original)
            rows.append((name,frame,csi[:,0],original))
        if mesh is None:
            mesh=Mesh(cfg,FirstHit(DEFAULT_HIT),"full64")
            catalog=SpecularFaces(cfg,ASSETS)
        f=frequency_offsets(cfg)
        measures=[]
        native=[]
        checked=[]
        unknown=[]
        for name,frame,h,rows_raw in rows:
            gains=reconstruct(union,frame["physical"],cfg,catalog,mesh,f)
            ids=set()
            field=np.zeros(h.shape,np.complex128)
            missed=np.zeros_like(field)
            first=np.zeros_like(field)
            native_raw_supported=0
            unverified_records=0
            for (link,chain),coef in gains.items():
                u,_,tx=link
                key=(u,tx,tuple(np.rint(coef["positions"][1:-1].ravel()*1e5).astype(int)),
                     tuple(np.rint(np.asarray(coef["materials"]).ravel()*1e5).astype(int)))
                if key in ids:
                    continue
                ids.add(key)
                c=coef["coeff"]*np.exp(-2j*np.pi*coef["length"]/299792458.*f)
                field[u,tx]+=c
                if len(chain)==1 and chain[0][0].startswith(ACTOR_PREFIX):
                    first[u,tx]+=c
            for k,paths in rows_raw.items():
                if k in gains:
                    native_raw_supported+=len(paths)
                    continue
                unverified_records+=len(paths)
                u,_,tx=k[0]
                for _,tau,c,*_ in paths:
                    missed[u,tx]+=c*np.exp(-2j*np.pi*tau*f)
            measures.append(dict(name=name,certified_components=len(ids),tested_keys=len(union),
                     native_search_supported=native_raw_supported,unresolved_native_records=unverified_records,
                     unresolved_coherent_energy=float(en(missed)),certified_actor_first_energy=float(en(first)),
                     inverse_diff_energy=float(en(field-h))))
            native.append(h)
            checked.append(field)
            unknown.append(missed)
            print(identity,name,len(ids),unverified_records,flush=True)
        a,b,u=map(np.stack,(native,checked,unknown))
        summary=dict(frames=measures,abs_NMSE=en(b-a)/en(a).clip(1e-30),
                    delta_NMSE=en((b[1:]-b[:1])-(a[1:]-a[:1]))/en(a[1:]-a[:1]).clip(1e-30))
        evidence[identity]=summary
        np.savez_compressed(out/f"certified-{identity}.npz",raw=a,physical_finite=b,unresolved_raw=u)
    write_json(target,dict(groups=evidence,cpu_wall_s=perf_counter()-start,
              protocol="Independent finite geometry on shared observed surface-chain union. Keep unresolved native field and raw multiplicity. No claim of complete EM truth."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    evaluate(p.parse_args().out)
