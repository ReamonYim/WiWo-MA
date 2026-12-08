"""Real closed environment clocks, propagation snapshots and stress tests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from dcn2_bench import timing
from dcn2_mechanics import packet_rows
from dcn4_city import read, write_json
from dcn4_mechanics import MobilityWorld
from ssnaes_domain import OUT, STEP, targets, world_for
from ssnaes_runtime import ResidentEvolution
from wiwo_ma.platform.storage import decode


def plant(out):
    plan=read(out/"plans/episode-15.json")
    scene,cfg,world=world_for(plan["spec"])
    snapshot=decode(plan["frames"][0]["controller"])
    world.restore(snapshot)
    return scene,cfg,world,snapshot,plan["spec"]


def choose(world,spec,seed):
    if world.tick%10:
        return []
    s=dict(spec,phase=spec["phase"]+.17*seed)
    return targets(world.config,s,world.tick)


def worker(out,count):
    global WORLDS, SPEC, ANCHOR
    scene,cfg,_,ANCHOR,SPEC=plant(out)
    WORLDS=[MobilityWorld(cfg,scene.vehicle) for _ in range(count)]
    reset_worlds()


def reset_worlds():
    for world in WORLDS:
        world.restore(ANCHOR)


def move_tick(pair):
    start,count=pair
    rows=[]
    for i,w in enumerate(WORLDS[:count]):
        rows.append(w.apply(choose(w,SPEC,start+i), (w.tick+1)*STEP,packet=True))
    return np.stack(rows)


def make_branches(args):
    start,count=args
    result=[]
    for i,w in enumerate(WORLDS[:count]):
        w.restore(ANCHOR)
        spec=dict(SPEC,phase=SPEC["phase"]+.033*(start+i))
        cmd=targets(w.config,spec,w.tick,branch=(-1+2*((i+start)%67)/66))
        tracks=[]
        for j in range(40):
            tracks.append(w.apply(cmd if j==0 else [], (w.tick+1)*STEP,packet=True))
        result.append(np.stack(tracks))
    return np.stack(result,axis=1)


def clocks(out, destination, method, mode):
    if destination.exists():
        raise FileExistsError(destination)
    timing_rows=[]
    ctx=get_context("fork")
    with ExitStack() as stack:
        workers = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=ctx, initializer=worker, initargs=(out,64),
        )) for _ in range(4)]
        resets = [pool.submit(reset_worlds) for pool in workers]
        for task in resets:
            task.result()
        with ResidentEvolution(out,method=method) as engine:
            initial=engine.init_s
            for n in (1,8,32,128,256):
                chunks=[(i*64,n//4+(i<n%4)) for i in range(4) if n//4+(i<n%4)]
                batch=[]
                if mode=="continuous":
                    n_samples=128
                    resets = [pool.submit(reset_worlds) for pool in workers[:len(chunks)]]
                    for task in resets:
                        task.result()
                    start=perf_counter()
                    engine.reset(n)
                    reset_s=perf_counter()-start
                    for t in range(n_samples+9):
                        a=perf_counter()
                        futures = [pool.submit(move_tick,chunk) for pool,chunk in zip(workers,chunks)]
                        packet=np.concatenate([task.result() for task in futures])
                        b=perf_counter()
                        engine.query(packet)
                        end=perf_counter()
                        if t>=9:
                            batch.append(dict(wall_s=end-a,mechanical_and_pack_s=b-a,**engine.last))
                else:
                    n_samples=16 if n<32 else 8
                    engine.reset(n)
                    start=perf_counter()
                    engine.clone_state()
                    reset_s=perf_counter()-start
                    for t in range(n_samples+1):
                        a=perf_counter()
                        futures = [pool.submit(make_branches,chunk) for pool,chunk in zip(workers,chunks)]
                        tracks=np.concatenate([task.result() for task in futures],axis=1)
                        b=perf_counter()
                        q=perf_counter()
                        engine.restore_state()
                        restore=perf_counter()-q
                        events=[]
                        for frame in tracks:
                            engine.query(frame)
                            events.append(engine.last)
                        if t:
                            batch.append(dict(wall_s=perf_counter()-a,mechanical_and_pack_s=b-a,
                                snapshot_restore_s=restore,GPU_graph_s=sum(x["GPU_graph_s"] for x in events),
                                H2D_s=sum(x["H2D_s"] for x in events),allocated=max(x["allocated"] for x in events),
                                reserved=max(x["reserved"] for x in events)))
                summary=timing(batch)
                rate=n/summary["wall_s"]["median"]
                timing_rows.append(dict(size=n,repetitions=len(batch),seconds=summary,branches_or_steps_per_second=rate,
                                        initial_anchor_setup_s=reset_s))
                print(mode,method,n,round(rate,3),flush=True)
    write_json(destination,dict(method=method,mode=mode,stage=timing_rows,worker_init_s=initial,
        wall_clock_scope="Each 0.4 s branch executes 40 physical and RF steps. Continuous mode executes one step.",
        root_CPU_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,online_RT=0))


def pressure(out,destination,n,method):
    if destination.exists():
        raise FileExistsError(destination)
    _,cfg,w,snapshot,spec=plant(out)
    with ResidentEvolution(out,method=method) as gpu:
        gpu.reset(1)
        first=perf_counter()
        samples=[]
        done=0
        episodes=[]
        resets=[]
        branch_parity=None
        while done<n:
            tick=perf_counter()
            w.restore(snapshot)
            gpu.reset(1)
            resets.append(perf_counter()-tick)
            count=min(n-done,round(cfg["timing"]["duration_s"]/STEP)-w.tick)
            assert count>0
            begin=w.time
            for j in range(count):
                t0=perf_counter()
                pack=w.apply(choose(w,spec,len(episodes)),(w.tick+1)*STEP,packet=True)[None]
                t1=perf_counter()
                answer=gpu.query(pack)
                assert answer.shape==(1,1+40*4*8)
                samples.append(dict(wall_s=perf_counter()-t0,mechanical_and_pack_s=t1-t0,**gpu.last))
                done+=1
                if j==0 and not episodes:
                    gpu.clone_state()
                    z=w.apply([], (w.tick+1)*STEP, packet=True)[None]
                    result1=gpu.query(z,full=True)
                    gpu.restore_state()
                    result2=gpu.query(z,full=True)
                    np.testing.assert_array_equal(result1,result2)
                    w.restore(snapshot)
                    w.apply(choose(w,spec,0),(w.tick+1)*STEP,packet=True)
                    gpu.restore_state()
                    branch_parity=float(abs(result1-result2).max())
                if done%500==0:
                    print(method,done,round(perf_counter()-first,3),flush=True)
            episodes.append(dict(steps=count,start_s=begin,end_s=w.time,physics_s=w.time-begin))
        wall=perf_counter()-first
    write_json(destination,dict(method=method,steps=n,episodes=episodes,resets=len(episodes)-1,dt_s=STEP,
        online_RT=0,wall_s=wall,model_setup_s=gpu.init_s,initialization_s=resets,steps_s=n/wall,
        causal_branch_replay_max_abs=branch_parity,timing=timing(samples),
        CPU_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("continuous","branch","stress"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--result",type=Path,required=True)
    p.add_argument("--method",choices=("hybrid","recurrent","absolute","cir","v4"),default="hybrid")
    p.add_argument("--count",type=int,default=10000)
    a=p.parse_args()
    if a.op=="stress":
        pressure(a.out,a.result,a.count,a.method)
    else:
        clocks(a.out,a.result,a.method,a.op)
