"""Schedule finite certification and freeze its measured coverage before learning."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from dcn4_city import digest, read, write_json
from ssnaes_v2_certify import energy
from ssnaes_v2_data import OUT, SCALES, locations


def certify(out, *, follow):
    plan=read(out/"plan.json")
    waiting={p["id"]:p for p in plan["trajectories"]}
    active={}
    started=time.monotonic()
    while waiting or active:
        native_finished=len([p for p in (out/"native").glob("lane-*/run.json") if read(p)["completed"]])==4
        limit=2 if native_finished else 1
        for identity,(job,stream) in list(active.items()):
            status=job.poll()
            if status is not None:
                stream.close()
                del active[identity]
                if status:
                    raise RuntimeError(f"{identity} certificate failed, see its log")
        for identity,row in list(waiting.items()):
            result=out/"certified"/f"{identity}.json"
            if result.exists():
                assert digest(result.with_suffix(".npz"))==read(result)["array_sha256"]
                del waiting[identity]
                continue
            files=locations(out,identity)
            t=read(out/"plans"/f"{identity}.json")
            expected={f"{i:03d}-{b}" for i,f in enumerate(t["frames"])
                      for b in ((100000,200000) if f["budget200"] else (100000,))}
            if len(active)<limit and expected<=files.keys():
                log=out/"logs"/f"certify-{identity}-{time.time_ns()}.log"
                stream=log.open("w")
                active[identity]=(subprocess.Popen(
                    [sys.executable,str(Path(__file__).with_name("ssnaes_v2_certify.py")),identity,"--out",str(out)],
                    stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")),stream)
                del waiting[identity]
        if waiting:
            failures=[read(p) for p in (out/"native").glob("lane-*/run.json") if read(p).get("failed")]
            if failures or time.monotonic()-started>4300 or not follow and not active:
                raise RuntimeError(f"Pending native or certification output for {list(waiting)}")
        if waiting or active:
            time.sleep(3)
    gate(out)


def gate(out):
    source=out/"plan.json"
    plan=read(source)
    receipts={}
    scope={}
    closures=[]
    for row in plan["trajectories"]:
        label=row["id"]
        p=out/"certified"/f"{label}.json"
        result=read(p)
        f=p.with_suffix(".npz")
        assert result["plan_sha256"]==row["sha256"] and result["array_sha256"]==digest(f)
        receipts[label]=dict(json_sha256=digest(p),arrays=result["array_sha256"])
        coverage=[x["matched_raw_rows"]/max(x["raw_rows"],1) for x in result["frames"]]
        assert max(x["raw_export_closure_NMSE"] for x in result["frames"])<1e-10
        entry=dict(split=row["split"],frames=row["frames"],min_certified_modes=min(
            x["independent_modes"] for x in result["frames"]),median_native_records_correspondence=np.median(coverage))
        with np.load(f,allow_pickle=False) as data:
            raw=data["raw100"]
            physical=data["certified"].sum(1)
            terms=data["terms100"]
            increments=data["delta_cert_components"]
            resolved=physical[1:]-physical[:-1]
            np.testing.assert_allclose(increments.sum(1),resolved,rtol=1e-5,atol=6e-9)
            entry["raw_cert_delta_global_NMSE"]=(
                energy(np.diff(raw,axis=0)-resolved)/max(energy(resolved),1e-30))
            entry["birth_and_death_energy"]=[energy(increments[:,j]) for j in (1,2)]
            entry["certified_actor_first_coverage"]=int(data["certified_coverage"][:,3].sum())
            entry["unresolved_raw_actor_links"]=int(data["unresolved_links"][:,1].sum())
            if row["kind"]=="micro":
                roles={x["role"] for x in result["frames"]}
                assert all(f"translation-lambda-{n}" in roles and f"return-lambda-{n}" in roles for n in SCALES)
                inds=[i for i,x in enumerate(result["frames"]) if x["role"].startswith("return-") or x["role"] in ("closure","hold-repeat")]
                same=max(float(abs(physical[i]-physical[0]).max()) for i in inds)
                # Stationary geometry and channel synthesis may use different
                # operations across vector batches, but matching endpoint
                # traces must close to the stored Full64 numerical floor.
                assert same<2e-9, (label,same)
                closures.append(same)
                entry.update(closed_certified_max_abs=same,
                    closed_raw_max_abs=max(float(abs(raw[i]-raw[0]).max()) for i in inds),
                    extra_record_delta_energy=energy(np.diff(terms[:,0],axis=0)),
                    raw_delta_energy=energy(np.diff(raw,axis=0)))
        scope[label]=entry
    assert len(closures)==3
    folds=Counter(m["split"] for m in scope.values() if m["split"]!="diagnostic")
    assert folds=={"train":4,"validation":2,"test":2}
    result=out/"certification-gate.json"
    if not result.exists():
        write_json(result,dict(plan_sha256=digest(source),certified_receipts=receipts,coverage=scope,
            usable_certified_subfields=True,certified_is_complete_field=False,
            restrictions="Use matched first-order Actor subfields and coverage masks only. Preserve raw fields and candidate uncertainties; never supervise missing certified modes as zero."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--follow",action="store_true")
    a=p.parse_args()
    certify(a.out,follow=a.follow)
