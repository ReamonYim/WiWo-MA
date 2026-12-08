"""Freeze a 1080-tick rollout before adding dense normal-speed checkpoints."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_capture import physical_hash
from dcn4_city import digest, read, write_json
from dcn_env import communication
from pnwo_anchor_kernels import deployed
import ssnaes_v2_long as old
from ssnaes_v3_common import OUT, V1, V2
from ssnaes_v3_runtime import ResidentV3

FRESH=(30,125,175,210,275,320,365,390,395,397,398,399,401,402,404,
       405,407,408,410,411,413,414,416,417,419,420,422,423,425,426)
HISTORICAL=old.NEW


def forecast(out):
    root=out/"long"
    root.mkdir(exist_ok=True)
    commit=root/"prediction-commit.json"
    if commit.exists():
        value=read(commit)
        assert digest(root/"predictions.npz")==value["predictions_sha256"]
        assert digest(out/"fit/frozen.json")==value["weights_sha256"]
        return
    old.NEW=HISTORICAL+FRESH
    _,_,states,packet=old.trajectory()
    times=[]
    fields=[]
    start=perf_counter()
    with ResidentV3(out) as engine:
        for i,p in enumerate(packet):
            y=engine.query(p[None],full=i in states)
            if i in states:
                times.append(i)
                fields.append(y[0])
        with np.load(V1/"paths/reconvergent.npz",allow_pickle=False) as z:
            branches=z["packets"]
        engine.reset()
        engine.clone_state()
        same=[]
        for q in branches:
            engine.restore_state()
            for p in q[:-1]:
                engine.query(p[None])
            same.append(engine.query(q[-1:],full=True))
        np.testing.assert_array_equal(*same)
    value=dict(steps=1080,step_s=old.STEP,old_reference_samples=[i for i in times if i not in FRESH],
        fresh_native_samples=FRESH,state_hashes={str(k):physical_hash(v) for k,v in states.items()})
    old.save_states(root,states,value["state_hashes"])
    output=root/"predictions.npz"
    temp=root/".predictions.npz"
    np.savez_compressed(temp,H=np.stack(fields),ticks=times)
    temp.replace(output)
    write_json(root/"plan.json",value)
    write_json(commit,dict(predictions_sha256=digest(output),plan_sha256=digest(root/"plan.json"),
        weights_sha256=digest(out/"fit/frozen.json"),full_radio_steps=len(packet),online_RT=0,
        terminal_same_state_max_abs=float(abs(same[0]-same[1]).max()),runtime_s=perf_counter()-start))


def acquire(out,lane):
    assert tuple(read(out/"long/plan.json")["fresh_native_samples"])==FRESH
    old.NEW=FRESH
    old.acquire(out,lane)


def evaluate(out):
    root=out/"long"
    commit=read(root/"prediction-commit.json")
    assert digest(root/"predictions.npz")==commit["predictions_sha256"]
    with np.load(root/"predictions.npz",allow_pickle=False) as z:
        pred,ticks=z["H"],z["ticks"]
    samples=[]
    records=[]
    for i in ticks:
        if i in FRESH:
            p,=root.glob(f"lane-*/step-{i:04d}")
        elif i in HISTORICAL:
            p,=(V2/"long").glob(f"lane-*/step-{i:04d}")
        else:
            p=V1/"long-holdout"/f"step-{i:04d}"
        receipt=read(p/"receipt.json")
        assert digest(p/"channel.npz")==receipt["CSI_sha256"]
        assert read(root/"plan.json")["state_hashes"][str(i)]==receipt["physical_sha256"]
        with np.load(p/"channel.npz",allow_pickle=False) as z:
            samples.append(z["H"][:,0])
        records.append(dict(step=int(i),channel_sha256=receipt["CSI_sha256"],source=str(p),fresh=bool(i in FRESH)))
    y=np.stack(samples)
    dh,dy=np.diff(pred,axis=0),np.diff(y,axis=0)
    def power(h):
        return np.sum(abs(h)**2,axis=(1,2,3),dtype=np.float64)
    gaps=np.diff(ticks)
    metrics=dict(steps=ticks,gaps_ticks=gaps,CSI_NMSE=power(pred-y)/power(y).clip(1.e-30),
        delta_NMSE=power(dh-dy)/power(dy).clip(1.e-24),delta_energy=power(dy),power_ratio=power(pred)/power(y).clip(1.e-30),
        raw_MRT=communication(y),deployed_MRT=np.array([deployed(a,b) for a,b in zip(y,pred,strict=True)]),
        fresh_solves=len(FRESH),dense_10ms_pairs=int(np.count_nonzero(gaps==1)),source=records,
        scope="1080 physical increments without reset. Metrics are limited to sampled check points, with 10 ms pairs identified. Historical plus new post-freeze Raw100K.")
    write_json(root/"result.json",metrics)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("forecast","capture","report"))
    p.add_argument("--lane",type=int,choices=range(4))
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    if a.op=="capture":
        if a.lane is None:
            p.error("capture requires --lane")
        acquire(a.out,a.lane)
    else:
        (forecast if a.op=="forecast" else evaluate)(a.out)
