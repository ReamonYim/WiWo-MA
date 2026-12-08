"""Time actual Full64 interaction, including all 40 RF steps for each branch."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from dcn2_bench import timing
from dcn4_city import read, write_json
from ssnaes_bench import choose, plant
from ssnaes_domain import STEP, targets
from ssnaes_v2_common import OLD, OUT
from ssnaes_v2_mechanics import TransactionWorld
from ssnaes_v2_runtime import ResidentV2


def worker():
    global WORLDS,SPEC,ANCHOR
    scene,cfg,_,ANCHOR,SPEC=plant(OLD)
    WORLDS=[TransactionWorld(cfg,scene.vehicle) for _ in range(64)]
    reset()


def reset():
    for w in WORLDS:
        w.restore(ANCHOR)


def tick(count,lane):
    return np.stack([w.apply(choose(w,SPEC,64*lane+i),(w.tick+1)*STEP,packet=True)
                     for i,w in enumerate(WORLDS[:count])])


def branch(count,lane):
    seq=[]
    for i,w in enumerate(WORLDS[:count],64*lane):
        w.restore(ANCHOR)
        spec=dict(SPEC,phase=SPEC["phase"]+.033*i)
        a=targets(w.config,spec,w.tick,branch=-1+2*(i%67)/66)
        seq.append(np.stack([w.apply(a if j==0 else [],(w.tick+1)*STEP,packet=True) for j in range(40)]))
    return np.stack(seq,axis=1)


def propagation(out, engine):
    target=out/"propagation-v2.json"
    if target.exists():
        return
    scene,cfg,_,anchor,spec=plant(OLD)
    world=TransactionWorld(cfg,scene.vehicle)
    world.restore(anchor)
    engine.reset()
    records=[]
    for j in range(68):
        packet=world.apply(choose(world,spec,2),(world.tick+1)*STEP,packet=True)
        value=engine.query(packet[None],full=True)
        assert value.shape==(1,40,64,64) and np.isfinite(value).all()
        if j>=8:
            records.append(engine.last)
    write_json(target,dict(graph=timing(records),samples=len(records),setup_s=engine.init_s,
        scope="CUDA-synchronized resident geometry and complete Full64 readout. Separate host transport; no reward construction."))


def run(out,mode):
    selected=read(out/"fit/frozen.json")["selected"]
    target=out/f"timing-{mode}.json"
    if target.exists():
        return
    data=[]
    branch_batch_parity=None
    with ExitStack() as stack:
        engine=stack.enter_context(ResidentV2(out))
        if mode=="continuous":
            propagation(out,engine)
        ctx=get_context("fork")
        pool=[stack.enter_context(ProcessPoolExecutor(max_workers=1,mp_context=ctx,initializer=worker)) for _ in range(4)]
        for n,reps in zip((1,8,32,128,256),((96,48,24,16,12) if mode=="continuous" else (12,8,4,3,3)),strict=True):
            futures=[p.submit(reset) for p in pool]
            for f in futures:
                f.result()
            engine.reset()
            engine.clone_state()
            groups=[(n//4+(k<n%4),k) for k in range(4)]
            function=tick if mode=="continuous" else branch
            clock=[]
            warmup=6 if mode=="continuous" else 1
            for i in range(warmup+reps):
                start=perf_counter()
                jobs=[p.submit(function,count,k) for p,(count,k) in zip(pool,groups,strict=True) if count]
                labels=np.concatenate([p.result() for p in jobs],axis=0 if mode=="continuous" else 1)
                t=perf_counter()
                if mode=="continuous":
                    engine.query(labels)
                    stages=[engine.last]
                else:
                    engine.restore_state()
                    stages=[]
                    steps_per_query=max(1,32//n)
                    if n==1 and i==0:
                        audit=labels[:8,0]
                        separate=np.concatenate([engine.query(p[None],full=True) for p in audit])
                        batched=engine.query(np.ascontiguousarray(audit),full=True)
                        branch_batch_parity=float(abs(separate-batched).max())
                        assert branch_batch_parity<=2e-9
                        engine.restore_state()
                    # This state-only backend can batch distinct RF timestamps.
                    # Each pose remains separately integrated and synthesized.
                    for step in range(0,len(labels),steps_per_query):
                        block=np.ascontiguousarray(labels[step:step+steps_per_query]).reshape(-1,640)
                        engine.query(block)
                        stages.append(engine.last)
                elapsed=perf_counter()-start
                if i>=warmup:
                    clock.append(dict(wall_s=elapsed,mechanics_pack_s=t-start,
                        graph_s=sum(k["GPU_graph_s"] for k in stages),H2D_s=sum(k["H2D_s"] for k in stages),
                        worker_s=sum(k["worker_s"] for k in stages),peak_allocated=max(k["allocated"] for k in stages),
                        peak_reserved=max(k["reserved"] for k in stages)))
            summary=timing(clock)
            data.append(dict(size=n,reps=reps,warmup=warmup,statistics=summary,per_sample=clock,
                             full_actions_per_second=n/summary["wall_s"]["median"]))
            print(mode,n,data[-1]["full_actions_per_second"],flush=True)
            write_json(target.with_name(f"timing-{mode}-progress.json"),dict(rows=data,selected=selected))
    write_json(target,dict(selected=selected,rows=data,online_RT=0,per_action_RF_reads=40 if mode=="branch" else 1,
        sequential_vs_temporal_batch_max_abs=branch_batch_parity,
        setup_s=engine.init_s,CPU_parent_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope="Matched mechanical states and actual Full64 online output; branch executes each physical and radio tick."))


def pressure(out,n):
    target=out/f"stress-{n}.json"
    if target.exists():
        return
    scene,cfg,_,anchor,spec=plant(OLD)
    world=TransactionWorld(cfg,scene.vehicle)
    with ResidentV2(out) as engine:
        t=perf_counter()
        done=0
        cases=[]
        stats=[]
        branch_error=None
        while done<n:
            engine.reset()
            world.restore(anchor)
            steps=min(round(cfg["timing"]["duration_s"]/STEP)-world.tick,n-done)
            for j in range(steps):
                start=perf_counter()
                pk=world.apply(choose(world,spec,len(cases)),(world.tick+1)*STEP,packet=True)
                b=perf_counter()
                engine.query(pk[None])
                stats.append(dict(wall_s=perf_counter()-start,mechanics_s=b-start,**engine.last))
                done+=1
                if branch_error is None:
                    engine.clone_state()
                    x=engine.query(pk[None],full=True)
                    engine.restore_state()
                    y=engine.query(pk[None],full=True)
                    np.testing.assert_array_equal(x,y)
                    branch_error=float(abs(x-y).max())
                if done%500==0:
                    print("stress",done,round(perf_counter()-t,2),flush=True)
            cases.append(steps)
        elapsed=perf_counter()-t
    write_json(target,dict(steps=n,episodes=cases,resets=len(cases)-1,wall_s=elapsed,online_RT=0,sample=timing(stats),
        reference_coverage="Runtime stability; independent sparse RT validation saved separately.",
        exact_same_packet_after_clone_restore=branch_error,vehicle_speed_scale=1))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("continuous","branch","stress"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--steps",type=int,default=10000)
    a=p.parse_args()
    pressure(a.out,a.steps) if a.mode=="stress" else run(a.out,a.mode)
