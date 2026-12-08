"""Time V4 numerical replay, 10 ms steps and 0.4 s counterfactuals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from dcn2_bench import bank, bench_site, compile_actions, initialize, timing
from dcn2_mechanics import CertifiedWorld
from dcn3_bench import action, micro_batch, micro_init, timing_env
from dcn3_clock import ContinuousWorld
from dcn4_city import OUT, write_json
from dcn4_holdout import moving_user_configuration
from dcn4_mechanics import MobilityWorld
from dcn4_runtime import ResidentV4


def multi(root, output, kind):
    c, v, site = bench_site()
    t0 = (site["tick"]-40)//10/10
    ctx = get_context("fork")
    init, args = (micro_init, (c, v, 64)) if kind=="continuous" else (initialize, (c, v))
    world = CertifiedWorld(c, v)
    world.advance_to(t0)
    result = []
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx, initializer=init, initargs=args) as pool:
        if kind=="continuous":
            list(pool.map(micro_batch, [(1, i) for i in range(4)]))
        else:
            compile_actions(pool, world.snapshot(), [[]], t0)
        with ResidentV4(root) as gpu:
            initialization = gpu.init_s
            probe = ContinuousWorld(c, v)
            probe.restore(world.snapshot())
            packet = probe.apply([], t0+.01, packet=True)[None]
            core = gpu.query(packet, full=True)
            observed = gpu.query(packet)
            np.testing.assert_allclose(core[:, :, :4, ::8].reshape(1, -1), observed[:, 1:],
                                       rtol=2e-6, atol=1e-10)
            samples = []
            for _ in range(50):
                gpu.query(packet, full=True)
                samples.append(gpu.last.copy())
            full = timing(samples)
            for size, n in ((1, 120), (8, 100), (32, 50), (128, 24), (256, 24)):
                fast = ContinuousWorld(c, v)
                fast.restore(world.snapshot())
                commands = list(bank(c, size))
                counts = [size//4+(i<size%4) for i in range(4)]
                records = []
                for i in range(n+3):
                    tick = perf_counter()
                    if kind=="continuous":
                        if size==1:
                            packed = fast.apply(action(c, 0, i), fast.time+.01, packet=True)[None]
                        else:
                            packed = np.concatenate(list(pool.map(micro_batch, [(k, j) for j, k in enumerate(counts)])))
                    elif size==1:
                        fast.restore(world.snapshot())
                        packed = fast.apply(commands[0], t0+.4, packet=True)[None]
                    else:
                        packed, _ = compile_actions(pool, world.snapshot(), commands, t0+.4)
                    io, _ = timing_env(gpu, packed, tick)
                    if i>=3:
                        records.append(io)
                seconds = timing(records)
                result.append(dict(size=size, repeats=n, seconds=seconds,
                                   throughput=size/seconds["wall_s"]["median"]))
                print(kind, size, n, result[-1]["throughput"], flush=True)
    write_json(output, dict(clock=kind, batch=result, full64_readout=full,
                            initialization_s=initialization, visibility="FP64 static known rays and whole vehicle mesh",
                            parent_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, online_RT=0))


def stress(root, output, steps):
    c, v, _ = bench_site()
    options = [(c, v, "training-road")]
    if (root/"holdout-plan.json").exists():
        scene, cfg = moving_user_configuration(root)
        options.append((cfg, scene.vehicle, "independent-road-and-moving-receivers"))
    before = perf_counter()
    rows, episodes = [], []
    with ResidentV4(root) as gpu:
        first = ContinuousWorld(c, v)
        dt = c["timing"]["mechanics_dt_s"]
        gpu.query(first.apply([], dt, packet=True)[None])
        init = perf_counter()-before
        start = perf_counter()
        done = 0
        while done<steps:
            cfg, car, label = options[len(episodes)%len(options)]
            duration = cfg["timing"]["duration_s"]
            n = min(round(duration/dt), steps-done)
            instance = MobilityWorld(cfg, car)
            for t in range(n):
                b = perf_counter()
                p = instance.apply(action(cfg, len(episodes), t), (t+1)*dt, packet=True)[None]
                summary, obs = timing_env(gpu, p, b)
                rows.append(summary)
                done+=1
                if t==0 or done%500==0:
                    h = gpu.query(p, full=True)
                    assert h.shape==(1, 40, 64, 64) and np.isfinite(h).all()
                    np.testing.assert_allclose(obs[:, 1:], h[:, :, :4, ::8].reshape(1, -1),
                                               rtol=2e-6, atol=2e-10)
                if done%500==0:
                    print(done, perf_counter()-start, flush=True)
            episodes.append(dict(road=label, n=n, physical_s=instance.time))
        wall = perf_counter()-start
    write_json(output, dict(steps=steps, wall_s=wall, initialization_s=init, time_step_s=dt,
                            speed_factor=1., latency=timing(rows), throughput=steps/wall,
                            episodes=episodes, reset_count=len(episodes)-1, online_RT=0,
                            parent_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode", choices=("continuous", "branch", "stress"))
    args.add_argument("--out", type=Path, default=OUT)
    args.add_argument("--result", type=Path, required=True)
    args.add_argument("--count", type=int, default=10000)
    a = args.parse_args()
    if a.result.exists():
        raise FileExistsError(a.result)
    if a.mode=="stress":
        stress(a.out, a.result, a.count)
    else:
        multi(a.out, a.result, a.mode)
