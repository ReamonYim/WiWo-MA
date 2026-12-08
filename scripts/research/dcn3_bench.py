"""Separate normal-speed 10 ms environment ticks from .4 s action branches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from dcn2_bench import bank,bench_site,compile_actions,initialize,timing
from dcn2_device import Device
from dcn2_mechanics import CertifiedWorld
from dcn3_capture import ASSETS,OUT,OLD,DynamicScenes,read
from dcn3_clock import ContinuousWorld
from dcn3_runtime import Resident
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.storage import encode


def action(cfg,episode,index):
    if index%43:
        return []
    b=cfg["base_stations"][0]; j=(1,6,10,15)[(index//43+episode)%4]
    a=np.sin(.19*episode+.00177*index)
    return [constrained_target(cfg,b["id"],b["panels"][j]["id"],[.0021*a,0,0],[0,0,.0018*a])]


def timing_env(gpu,pack,tick_start):
    arrival=perf_counter()
    response=gpu.query(pack)
    wall=perf_counter()-tick_start
    return dict(wall_s=wall,mechanics_and_pack_s=arrival-tick_start,**gpu.last),response


def new_route(out):
    item=read(out/"holdout-plan.json")["item"]
    s=DynamicScenes(ASSETS,"full64")
    return s.configuration(item),s.vehicle


def stress(data,cp,output,count,out,version):
    if output.exists():
        raise FileExistsError(output)
    cfg,car,_=bench_site()
    sources=[(cfg,car,"train-road")]
    if (out/"holdout-plan.json").exists():
        c,v=new_route(out)
        sources.append((c,v,"new-vehicle-trajectory"))
    duration=0.; traversals=[]
    observations=[]
    st=perf_counter()
    with Resident(data,cp,version=version,mesh=out/"actor-bvh.npz") as gpu:
        ready=perf_counter()
        waits=[]; confirmations=[]
        done=0
        episode=0
        while done<count:
            cfg,vehicle,label=sources[episode%len(sources)]
            world=ContinuousWorld(cfg,vehicle)
            dt=cfg["timing"]["mechanics_dt_s"]
            allowed=min(round(cfg["timing"]["duration_s"]/dt),count-done)
            if episode==0:
                gpu.query(world.apply([],dt,packet=True)[None])
                world=ContinuousWorld(cfg,vehicle)
                ready=perf_counter()
            latest=None
            begin=perf_counter()
            changed=0
            for step in range(allowed):
                when=perf_counter()
                cmd=action(cfg,episode,step)
                packet=world.apply(cmd,(step+1)*dt,packet=True)[None]
                tick,ob=timing_env(gpu,packet,when)
                waits.append(tick)
                value=ob[0,1:].copy()
                if latest is not None:
                    changed+=int(not np.array_equal(value,latest))
                latest=value
                done+=1
                if step==0 or (done%500==0) or done==count:
                    measured=gpu.query(packet,full=True)
                    assert measured.shape==(1,40,64,64) and np.isfinite(measured).all()
                    np.testing.assert_allclose(measured[:,:,:4,::8].reshape(1,-1),ob[:,1:],rtol=1e-6,atol=2e-10)
                    confirmations.append(dict(step=done,episode=episode,physical_time=world.time,**gpu.last))
                if done%500==0:
                    print("normal-speed",done,episode,round(perf_counter()-ready,2),flush=True)
            traversals.append(dict(episode=episode,name=label,steps=allowed,simulated_s=world.time,
                                   quiet_certified_ticks=getattr(world,"quiet_ticks",0),observation_changes=changed))
            duration+=world.time
            observations.append(perf_counter()-begin)
            episode+=1
        wall=perf_counter()-ready
    write_json(output,dict(model=version,steps=count,wall_s=wall,setup_s=ready-st,
                dt_s=dt,vehicle_speed_factor=1.0,simulated_total_s=duration,
                individual_episodes=traversals,episode_resets=len(traversals)-1,
                latency=timing(waits),steps_per_second=count/wall,
                sample_full_field_equivalence=confirmations,online_rt_calls=0,
                CPU_self_RSS_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                scope="No pose/field cache; each command generated from the current run counter. Only trajectory CSV is exogenous; episodes reset at original route duration."))


def micro_init(config,car,count):
    global WORLDS,TOTAL,CONFIG
    CONFIG=config
    TOTAL=0
    WORLDS=[ContinuousWorld(CONFIG,car) for _ in range(count)]
    for j,w in enumerate(WORLDS):
        w.advance_to((j%9)*.02)


def micro_batch(task):
    global TOTAL
    n,seed=task
    dt=CONFIG["timing"]["mechanics_dt_s"]
    group=[]
    for j,w in enumerate(WORLDS[:n]):
        cmd=action(CONFIG,j+seed,TOTAL)
        group.append(w.apply(cmd,w.time+dt,packet=True))
    TOTAL+=1
    return np.stack(group)


def direct_parity(ref,fast,archived,accelerated,cfg):
    time=ref.time;dt=cfg["timing"]["mechanics_dt_s"]
    packets=[]
    for step in range(100):
        cmd=action(cfg,0,step)
        t=time+(step+1)*dt
        ref.apply(cmd,t)
        p=fast.apply(cmd,t,packet=True)
        assert encode(ref.snapshot())==encode(fast.snapshot())
        if step%20==0:
            packets.append(p)
    buf=np.stack(packets)
    x=archived.query(buf,full=True);y=accelerated.query(buf,full=True)
    np.testing.assert_allclose(x,y,rtol=3e-6,atol=1e-10)
    reward1=archived.query(buf);reward2=accelerated.query(buf)
    np.testing.assert_allclose(reward1[:,1:],reward2[:,1:],rtol=3e-6,atol=1e-10)
    np.testing.assert_allclose(reward1[:,0],reward2[:,0],rtol=3e-6,atol=1e-6)
    return dict(steps=100,identical_controller_snapshots=True,
                csi_complex_max_abs=float(abs(x-y).max()),
                observation_complex_max_abs=float(abs(reward1[:,1:]-reward2[:,1:]).max()),
                reward_abs=float(abs(reward1[:,0]-reward2[:,0]).max()))


def multi(data,cp,output,out,version):
    if output.exists():
        raise FileExistsError(output)
    cfg,car,site=bench_site()
    t0=(site["tick"]-40)//10/10
    context=get_context("fork")
    stages=[]
    # All workers start before opening the GPU pipe.
    with ProcessPoolExecutor(max_workers=4,mp_context=context,
                             initializer=micro_init,initargs=(cfg,car,64)) as micro,          ProcessPoolExecutor(max_workers=4,mp_context=context,initializer=initialize,initargs=(cfg,car)) as action_pool:
        control=CertifiedWorld(cfg,car); control.advance_to(t0)
        fast=ContinuousWorld(cfg,car);fast.restore(control.snapshot())
        ref=CertifiedWorld(cfg,car);ref.restore(control.snapshot())
        compile_actions(action_pool,control.snapshot(),[[]],t0)
        list(micro.map(micro_batch,[(1,i) for i in range(4)]))
        with Resident(data,cp,version=version,mesh=out/"actor-bvh.npz") as gpu:
            if version=="v2":
                with Device(data,cp) as old:
                    parity=direct_parity(ref,fast,old,gpu,cfg)
            else:
                parity=None
            for count in (1,8,32,128,256):
                one=ContinuousWorld(cfg,car);one.restore(control.snapshot())
                need=[count//4+(i<count%4) for i in range(4)]
                stats=[]
                for step in range(13):
                    b=perf_counter()
                    if count==1:
                        packet=one.apply(action(cfg,0,step),one.time+.01,packet=True)[None]
                    else:
                        packet=np.concatenate(list(micro.map(micro_batch,[(n,i) for i,n in enumerate(need)])))
                    result,_=timing_env(gpu,packet,b)
                    if step>=3:
                        stats.append(result)
                stages.append(dict(batch=count,clock="continuous_10ms_independent",timing=timing(stats),
                                   throughput=count/np.median([x["wall_s"] for x in stats])))
                commands=list(bank(cfg,count))
                stats=[]
                for trial in range(4):
                    b=perf_counter()
                    if count==1:
                        fast.restore(control.snapshot())
                        packet=fast.apply(commands[0],t0+.4,packet=True)[None]
                    else:
                        packet,_=compile_actions(action_pool,control.snapshot(),commands,t0+.4)
                    result,_=timing_env(gpu,packet,b)
                    if trial:
                        stats.append(result)
                stages.append(dict(batch=count,clock="same_initial_400ms_counterfactual",timing=timing(stats),
                                   throughput=count/np.median([x["wall_s"] for x in stats])))
                print(version,count,stages[-2]["throughput"],stages[-1]["throughput"],flush=True)
            clock=fast.apply([],fast.time+.01,packet=True)[None]
            gpu.query(clock,full=True)
            samples=[]
            for _ in range(16):
                gpu.query(clock,full=True)
                samples.append(gpu.last.copy())
    write_json(output,dict(version=version,stages=stages,mechanical_and_field_equivalence=parity,
                full64_readout=timing(samples),online_RT=0,
                peak_parent_RSS_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                scope="Separate continuous 10ms independent replicas and legal .4s same-initial branches. Latter excludes warmup."))


def verify_clock(data, cp, output, out, version):
    if output.exists():
        raise FileExistsError(output)
    cfg, car, _ = bench_site()
    original = CertifiedWorld(cfg, car)
    faster = ContinuousWorld(cfg, car)
    samples = []
    endpoint_packets = []
    dt = cfg["timing"]["mechanics_dt_s"]
    for tick in range(300):
        end = (tick + 1) * dt
        commands = action(cfg, 2, tick - 16) if tick >= 16 else []
        variants = [("reference", original), ("optimized", faster)]
        if tick % 2:
            variants.reverse()
        timings = {}
        packets = {}
        for name, instance in variants:
            start = perf_counter()
            packets[name] = instance.apply(commands, end, packet=True)
            timings[name] = perf_counter() - start
        np.testing.assert_array_equal(packets["reference"], packets["optimized"])
        assert encode(original.snapshot()) == encode(faster.snapshot())
        if tick % 20 == 0:
            endpoint_packets.append(packets["optimized"])
        if tick > 4:
            samples.append(timings)

    states = np.stack(endpoint_packets)
    readouts = []
    with Resident(data, cp, version=version, mesh=out / "actor-bvh.npz") as gpu:
        rewards = gpu.query(states)
        field = gpu.query(states, full=True)
        np.testing.assert_allclose(rewards[:, 1:],
                                   field[:, :, :4, ::8].reshape(len(field), -1),
                                   atol=2e-10, rtol=1e-6)
        for _ in range(32):
            last = perf_counter()
            gpu.query(states[:1])
            readouts.append(dict(total=perf_counter() - last, **gpu.last))
    write_json(output, dict(
        ticks=300, mechanical_snapshots_identical=True, packets_bitwise_identical=True,
        quiet_ticks=faster.quiet_ticks, field_shape=list(field.shape),
        mechanical_and_pack_seconds=timing(samples), hot_single_readout=timing(readouts),
    ))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("stress","multi","verify-clock"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--result",type=Path,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--version",choices=("v2","v3"),default="v3")
    p.add_argument("--count",type=int,default=10000)
    a=p.parse_args()
    if a.version=="v2":
        v1=OLD.parent/"neural_wireless_environment_v1"
        data=a.data or v1/"dynamic-pack-8"
        cp=a.checkpoint or v1/"dynamic-physical"/"deployment.pt"
    else:
        data=a.data or a.out/"dataset"
        cp=a.checkpoint or a.out/"model-learn"/"frozen.pt"
    if a.op=="stress":
        stress(data,cp,a.result,a.count,a.out,a.version)
    elif a.op=="multi":
        multi(data,cp,a.result,a.out,a.version)
    else:
        verify_clock(data,cp,a.result,a.out,a.version)


if __name__=="__main__":
    main()
