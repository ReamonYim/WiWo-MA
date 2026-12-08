"""Timing and exact mechanical parity, plus continuous no-RT stress."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import resource

import numpy as np

from dcn2_capture import read
from dcn2_device import Device
from dcn2_mechanics import CertifiedWorld, packet_rows
from dcn_env import CUDAField, communication
from dcn_fit_summary import timing_summary
from pnwo_cir_capture import STUDY
from pnwo_cir_mechanics import SharedWorld
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import validate
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.storage import encode

ROOT=Path(__file__).resolve().parents[2]
V1=ROOT/"artifacts/neural_wireless_environment_v1"


def bench_site():
    items=read(STUDY/"plan.json")["groups"]
    site=next(x for x in items if x["id"]=="v3-00-pre_entry" and x["split"]=="development")
    scenes=DynamicScenes(ASSETS,"full64")
    return scenes.configuration(site),scenes.vehicle,site


def bank(cfg,count):
    b=cfg["base_stations"][0]
    for i in range(count):
        r=(i+1)/(count+1)
        choices=(1,6) if i%2 else (10,15)
        yield [constrained_target(cfg,b["id"],b["panels"][j]["id"],[(-1)**k*.003*r,0,0],
                                  [0,0,(-1)**k*.002*r]) for k,j in enumerate(choices)]


def initialize(cfg,vehicle):
    global WORLD
    WORLD=CertifiedWorld(cfg,vehicle)


def cases(task):
    snap,cmd,end=task
    states=[]
    prior=getattr(WORLD,"reuses",0)
    for action in cmd:
        WORLD.restore(snap)
        states.append(WORLD.apply(action,end,packet=True))
    return np.stack(states),getattr(WORLD,"reuses",0)-prior


def compile_actions(pool,snapshot,commands,end):
    if len(commands)==1:
        jobs=[commands]
    else:
        thickness=(len(commands)+3)//4
        jobs=[commands[i:i+thickness] for i in range(0,len(commands),thickness)]
    answers=list(pool.map(cases,((snapshot,a,end) for a in jobs)))
    return np.concatenate([part[0] for part in answers]),sum(part[1] for part in answers)


def timing(record):
    return {k:timing_summary([v[k] for v in record]) for k in record[0]}


def benchmark(pack,checkpoint,version,out,repeats=4):
    if out.exists():
        raise FileExistsError(out)
    cfg,car,site=bench_site()
    commands=list(bank(cfg,256))
    t0=(site["tick"]-40)//10/10
    stop=t0+.4
    world=CertifiedWorld(cfg,car)
    reference=SharedWorld(cfg,car)
    scene_start=perf_counter()
    world.advance_to(t0)
    reference.advance_to(t0)
    initialization=perf_counter()-scene_start
    assert encode(world.snapshot())==encode(reference.snapshot())
    snapshot=reference.snapshot()
    result=[]
    left,right=[],[]
    ref_times,new_times=[],[]
    for action in commands[:32]:
        world.restore(snapshot)
        reference.restore(snapshot)
        t=perf_counter()
        s=world.apply(action,stop)
        new_times.append(perf_counter()-t)
        t=perf_counter()
        reference.submit_many(action)
        q=reference.advance_to(stop)
        ref_times.append(perf_counter()-t)
        assert encode(s)==encode(q)
        assert encode(world.snapshot())==encode(reference.snapshot())
        world.restore(snapshot)
        compact=world.apply(action,stop,packet=True)
        np.testing.assert_array_equal(compact,packet_rows([s])[0])
        assert encode(world.snapshot())==encode(reference.snapshot())
        left.append(s)
        right.append(q)
    rejected=[]
    for invalid in (
        [dict(commands[0][0],position_m=[1e5,0,0])],
        [dict(commands[0][0],type="velocity",velocity_m_s=[1e5,0,0],duration_s=.1)],
        [commands[0][0],commands[0][0]],
    ):
        for w in (world,reference):
            w.restore(snapshot)
            try:
                w.submit_many(invalid)
            except ValueError:
                assert encode(w.snapshot())==encode(snapshot)
            else:
                raise AssertionError("Invalid actuator operation was admitted")
        rejected.append(True)
    parity=dict(terminal_snapshots_equal=32,rejected_and_rolled_back=rejected,
                optimized_mechanical_single_s=timing_summary(new_times),
                baseline_mechanical_single_s=timing_summary(ref_times))
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork"),initializer=initialize,initargs=(cfg,car)) as pool:
        # Start every fork before the CUDA worker's pipe exists. Otherwise
        # inherited write ends keep the CUDA process alive after parent close.
        compile_actions(pool,snapshot,[[]],t0)
        with Device(pack,checkpoint,version=version) as gpu:
            if version==1:
                with CUDAField(pack,checkpoint,graphs=True) as baseline:
                    flat=packet_rows(left[:4])
                    new=gpu.query(flat,full=True)
                    old=baseline(right[:4])
                    partial=gpu.query(flat)
                    expected=old[:,:,:4,::8].reshape(4,-1)
                    np.testing.assert_allclose(new,old,rtol=1.5e-5,atol=3e-10)
                    np.testing.assert_allclose(partial[:,1:],expected,rtol=1.5e-5,atol=3e-10)
                    np.testing.assert_allclose(partial[:,0].real,communication(old),rtol=2e-6,atol=1e-5)
                    parity.update(full64_elements=int(new.size),CSI_max_abs=float(abs(new-old).max()),
                                  observation_max_abs=float(abs(partial[:,1:]-expected).max()),
                                  reward_max_abs=float(abs(partial[:,0].real-communication(old)).max()))
            for n in (1,8,32,128,256):
                stamps=[]
                for trial in range(repeats+1):
                    t=perf_counter()
                    if n==1:
                        world.restore(snapshot)
                        pk=world.apply(commands[0],stop,packet=True)[None]
                        reuse=int(world.reuses>0)
                    else:
                        pk,reuse=compile_actions(pool,snapshot,commands[:n],stop)
                    mechanics=perf_counter()-t
                    output=gpu.query(pk)
                    elapsed=perf_counter()-t
                    assert np.isfinite(output).all()
                    if trial:
                        stamps.append(dict(n=n,wall_s=elapsed,mechanical_packet_s=mechanics,reused=reuse,**gpu.last))
                result.append(dict(batch=n,statistics=timing(stamps),raw=stamps,
                                   throughput=n/np.median([x["wall_s"] for x in stamps])))
                print("batch",n,result[-1]["throughput"],flush=True)
            stamp=gpu.last
            init_cuda=gpu.init_s
            full=[]
            pk=packet_rows(left[:1])
            gpu.query(pk,full=True)
            for _ in range(12):
                gpu.query(pk,full=True)
                full.append(gpu.last["field_s"])
    write_json(out,dict(model_version=version,mechanics=parity,cases=result,
                        reference_clock_dt=cfg["timing"]["mechanics_dt_s"],
                        horizon=stop-t0,scenery_init_s=initialization,device_worker_init_s=init_cuda,
                        full_readout_one_state_s=timing_summary(full),cpu_RSS_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        device_peak=stamp,rt_calls=0))


class Pace:
    """Use the same archived spatial route with an explicitly lower Actor speed."""

    def __init__(self,original,ratio):
        self.original=original
        self.ratio=ratio
        self.timestamps=original.timestamps/ratio

    def pose(self,t):
        x,orientation,v,w=self.original.pose(t*self.ratio)
        return x,orientation,v*self.ratio,w*self.ratio


def stress(pack,checkpoint,version,out,count):
    if out.exists():
        raise FileExistsError(out)
    cfg,car,_=bench_site()
    dt=cfg["timing"]["mechanics_dt_s"]
    scale=1. if count*dt<=cfg["timing"]["duration_s"] else .1
    if scale<1:
        car.track=Pace(car.track,scale)
        cfg=deepcopy(cfg)
        cfg["timing"]["duration_s"]=round(cfg["timing"]["duration_s"]/scale,6)
        cfg["actors"][0]["trajectory"][-1]["time_s"]=cfg["timing"]["duration_s"]
        cfg=validate(cfg)
    world=CertifiedWorld(cfg,car)
    timings=[]
    checks=[]
    changes=0
    previous=None
    start=perf_counter()
    with Device(pack,checkpoint,version=version) as gpu:
        gpu.query(packet_rows([world.state()]))
        prepared=perf_counter()
        for i in range(count):
            start_tick=perf_counter()
            if i%50==0:
                b=cfg["base_stations"][0]
                # Construct a new target from the run counter, not a cached CSI sequence.
                a=np.sin(i*.00213)
                cmd=[constrained_target(cfg,b["id"],b["panels"][1]["id"],[a*.0017,0,0],[0,0,a*.0014])]
            else:
                cmd=[]
            packet=world.apply(cmd,(i+1)*dt,packet=True)[None]
            gpu_start=perf_counter()
            observation=gpu.query(packet)
            end=perf_counter()
            if i>=1:
                changes+=int(not np.array_equal(previous,observation))
            previous=observation
            if not np.isfinite(observation).all():
                raise RuntimeError("Invalid stress observation")
            timings.append(dict(wall_s=end-start_tick,mechanical_packet_s=gpu_start-start_tick,**gpu.last))
            if (i+1)%min(500,count)==0 or i==count-1:
                spectrum=gpu.query(packet,full=True)
                assert spectrum.shape==(1,40,64,64) and np.isfinite(spectrum).all()
                np.testing.assert_allclose(spectrum[:,:,:4,::8].reshape(1,-1),observation[:,1:],rtol=1e-7)
                checks.append(dict(step=i+1,time_s=world.time,gpu=gpu.last))
                print("stress",i+1,world.time,perf_counter()-prepared,flush=True)
        wall=perf_counter()-prepared
    write_json(out,dict(model_version=version,steps=count,physical_duration_s=world.time,original_track_speed_factor=scale,
                        init_s=prepared-start,wall_s=wall,steps_per_s=count/wall,latency=timing(timings),
                        observation_changes=changes,rt_calls=0,full_spectrum_checks=checks,
                        dt_s=dt,cpu_RSS_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        policy_scope="Online sinusoidal legal target generator. Re-timed only Actor exogenous clock for long stress."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("bench","stress"))
    p.add_argument("--pack",type=Path,default=V1/"dynamic-pack-8")
    p.add_argument("--checkpoint",type=Path,default=V1/"dynamic-physical"/"deployment.pt")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--count",type=int,default=1000)
    p.add_argument("--version",type=int,default=1,choices=(1,2))
    a=p.parse_args()
    if a.mode=="bench":
        benchmark(a.pack,a.checkpoint,a.version,a.out)
    else:
        stress(a.pack,a.checkpoint,a.version,a.out,a.count)
