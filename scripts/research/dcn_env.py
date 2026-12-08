"""WiWo-MA interaction with a resident CUDA field and exact platform mechanics."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from pnwo_anchor_timing import receive, transmit

CUDA_PYTHON = "/root/anaconda3/envs/pointnet_gpu/bin/python"


def serve(pack, checkpoint, graphs=False):
    import torch

    from dcn_field import POSE
    from dcn_fit import forecast, precision_report, rate, runtime_load, sync, take

    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    torch.empty((), device=device)
    started = perf_counter()
    atlas, model, stored = runtime_load(pack, checkpoint, device)
    sync(device)
    sink = sys.stdout.buffer
    transmit(sink, dict(init_s=perf_counter()-started, **precision_report(device)))
    warmed = set()
    cached_graphs = {}
    with torch.inference_mode():
        while True:
            req, data = receive(sys.stdin.buffer)
            if req is None:
                return
            t = perf_counter()
            with np.load(BytesIO(data), allow_pickle=False) as arrays:
                state = {k:torch.from_numpy(arrays[k]).to(device) for k in POSE}
            sync(device)
            h2d = perf_counter()-t
            count = len(state["tx"])
            kind = stored["protocol"]["kind"]

            def run(batch):
                return forecast(atlas, model, batch, stored["cal"], kind, stored["dynamic"])[0]

            def query():
                output = []
                for i in range(0, count, 8):
                    batch = take(state, slice(i, i+8))
                    if graphs:
                        from dcn_cuda_graph import CapturedField
                        k = len(batch["tx"])
                        if k not in cached_graphs:
                            cached_graphs[k] = CapturedField(run, batch)
                        output.append(cached_graphs[k].run(batch))
                    else:
                        output.append(run(batch))
                return torch.cat(output)

            if count not in warmed:
                query()
                sync(device)
                warmed.add(count)
            t = perf_counter()
            channel = query()
            sync(device)
            wave = perf_counter()-t
            t = perf_counter()
            if req.get("partial"):
                assert channel.shape == (count, 40, 64, 64) and torch.isfinite(channel).all()
                arrays = dict(partial_csi=channel[:, :, :4, ::8].contiguous(),
                              reward=rate(channel,channel).sum(-1))
            else:
                arrays = {"H":channel}
            sync(device)
            observation_s = perf_counter()-t
            t = perf_counter()
            native = {k:v.cpu().numpy() for k,v in arrays.items()}
            copy = perf_counter()-t
            transmit(sink, dict(h2d_s=h2d, field_s=wave, d2h_s=copy,
                                gpu_observation_and_reward_s=observation_s, **precision_report(device)), native)


class CUDAField:
    """Only pose tensors cross the pipe. Compiled field data remain on the GPU."""

    def __init__(self, pack, checkpoint, python=CUDA_PYTHON, graphs=False):
        cmd = [python, str(Path(__file__).resolve()), "serve", "--pack", str(pack), "--checkpoint", str(checkpoint)]
        if graphs:
            cmd.append("--graphs")
        started = perf_counter()
        self.job = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.receipt, _ = receive(self.job.stdout)
        if not self.receipt:
            raise RuntimeError(f"Field worker failed to initialize: {self.job.wait()}")
        self.cold_s = perf_counter()-started

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.job.stdin.close()
        if self.job.wait() and error[0] is None:
            raise RuntimeError("Field worker failed")

    def _request(self, states, partial):
        from dcn_data import pose

        t = perf_counter()
        rows = [pose(x) for x in states]
        arrays = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
        encoding = perf_counter()-t
        transmit(self.job.stdin, dict(partial=partial), arrays)
        self.profile, data = receive(self.job.stdout)
        if self.profile is None:
            raise RuntimeError("Field worker closed during query")
        with np.load(BytesIO(data), allow_pickle=False) as p:
            result = dict(p)
        self.profile.update(roundtrip_s=perf_counter()-t, encoding_s=encoding)
        return result

    def __call__(self, states):
        h = self._request(states, partial=False)["H"]
        if h.shape != (len(states),40,64,64) or not np.isfinite(h).all():
            raise RuntimeError("Incomplete Full64 channel output")
        return h

    def observe(self, states):
        result = self._request(states, partial=True)
        assert result["partial_csi"].shape == (len(states),40,4,8)
        return result["partial_csi"], result["reward"]


def initialize(config, vehicle):
    from pnwo_cir_mechanics import SharedWorld
    global BRANCH_WORLD
    BRANCH_WORLD = SharedWorld(config, vehicle)


def fork(job):
    snapshot, actions, target = job
    BRANCH_WORLD.restore(snapshot)
    if actions:
        BRANCH_WORLD.submit_many(actions)
    return BRANCH_WORLD.advance_to(target)


def communication(h):
    x = h.transpose(0, 3, 1, 2)
    beams = x.conj() / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)
    matrix = abs(x @ beams.swapaxes(-1,-2))**2 / h.shape[1]
    signal = matrix.diagonal(axis1=-1,axis2=-2)
    return np.log2(1 + signal / (np.maximum(matrix.sum(-1)-signal, 0.)+1e-8)).mean(-2).sum(-1)


class WiWoMAEnv:
    """Per-state field queries with a partial-CSI policy observation by default."""

    def __init__(self, world, propagator, *, backend="neural_wireless_field", workers=None, horizon=.4, resident=False):
        if backend not in ("native_rt", "fast_physics", "neural_wireless_field"):
            raise ValueError(f"Unrecognized propagation backend {backend}")
        self.world = world
        self.solve = propagator
        self.backend = backend
        self.workers = workers
        self.horizon = horizon
        self.resident = resident
        self.initial = self.clone_state()
        self.channel = None
        self.observation = None
        self.reward = None
        if resident and (backend != "neural_wireless_field" or not hasattr(propagator, "observe")):
            raise ValueError("Resident observation requires a neural propagator with GPU reward")
        self.native_state_queries = 0

    def _query(self, states):
        if self.backend == "native_rt":
            self.native_state_queries += len(states)
        return self.solve(states)

    @staticmethod
    def _partial(state, partial):
        return dict(partial_csi=partial.copy(), panel_positions=state["positions"].copy(),
                    panel_rotations=state["rotations"].copy(), time_s=state["timestamp"])

    def _observe(self, state, channel):
        return self._partial(state, channel[:, :4, ::8])

    def clone_state(self):
        return self.world.snapshot()

    def restore_state(self, snapshot):
        self.world.restore(snapshot)
        self.channel = None
        self.observation = None
        self.reward = None

    def reset(self):
        self.restore_state(self.initial)
        return self.get_observation()

    def get_full_channel(self):
        if self.channel is None:
            self.channel = self._query([self.world.state()])[0]
        return self.channel.copy()

    def get_observation(self):
        if self.observation is None:
            state = self.world.state()
            if self.resident:
                parts, reward = self.solve.observe([state])
                self.observation = self._partial(state, parts[0])
                self.reward = float(reward[0])
            else:
                self.observation = self._observe(state, self.get_full_channel())
        return {k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in self.observation.items()}

    def get_reward(self):
        if self.reward is None:
            if self.resident:
                self.get_observation()
            else:
                self.reward = float(communication(self.get_full_channel()[None])[0])
        return self.reward

    def step(self, actions):
        checkpoint = self.clone_state()
        target = self.world.time + self.horizon
        try:
            if actions:
                self.world.submit_many(actions)
            state = self.world.advance_to(target)
            self.reward = None
            if self.resident:
                part, values = self.solve.observe([state])
                self.channel = None
                self.observation = self._partial(state, part[0])
                self.reward = float(values[0])
            else:
                self.channel = self._query([state])[0]
                self.observation = self._observe(state, self.channel)
        except BaseException:
            self.restore_state(checkpoint)
            raise
        return self.get_observation(), self.get_reward(), dict(time_s=state["timestamp"], backend=self.backend)

    def counterfactual_query(self, actions):
        return self.batch_step([actions])[0]

    def batch_step(self, action_bank):
        # Starts every legal fork at the identical mechanical/exogenous state.
        if not action_bank:
            return []
        start = perf_counter()
        snap = self.clone_state()
        target = self.world.time + self.horizon
        if self.workers is not None:
            jobs = ((snap, commands, target) for commands in action_bank)
            states = list(self.workers.map(fork, jobs, chunksize=1))
        else:
            states = []
            try:
                for commands in action_bank:
                    self.world.restore(snap)
                    if commands:
                        self.world.submit_many(commands)
                    states.append(self.world.advance_to(target))
            finally:
                self.world.restore(snap)
        mechanical = perf_counter()-start
        if self.resident:
            picked, rewards = self.solve.observe(states)
            t = perf_counter()
        else:
            fields = self._query(states)
            t = perf_counter()
            rewards = communication(fields)
            picked = fields[:, :, :4, ::8]
        output = [(self._partial(s, h), float(r), dict(time_s=s["timestamp"], backend=self.backend))
                  for s,h,r in zip(states,picked,rewards,strict=True)]
        self.profile = dict(mechanics_and_state_transfer_s=mechanical,
                            readout_reward_s=perf_counter()-t,
                            field=self.solve.profile, wall_s=perf_counter()-start)
        return output


def evaluate(pack, check, out, repeats, graphs=False, resident=False):
    from dcn_capture import read
    from dcn_fit_summary import timing_summary
    from pnwo_cir_capture import STUDY
    from pnwo_cir_mechanics import SharedWorld, bank
    from pnwo_dynamic_corpus import ASSETS, DynamicScenes, LEAD_TICKS
    from wiwo_ma.neural_sim_v3.native import write_json
    from wiwo_ma.platform.storage import encode

    if out.exists():
        raise FileExistsError(out)
    group = next(g for g in read(STUDY / "plan.json")["groups"] if g["id"] == "v3-00-pre_entry")
    t = perf_counter()
    scene = DynamicScenes(ASSETS, "full64")
    cfg = scene.configuration(group)
    world = SharedWorld(cfg, scene.vehicle)
    world.advance_to((group["tick"]-LEAD_TICKS)/100)
    actions = bank(cfg)
    setup = perf_counter()-t
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("fork"),
                             initializer=initialize, initargs=(cfg, scene.vehicle)) as pool:
        t = perf_counter()
        pool.submit(fork, (world.snapshot(), actions[0], group["tick"]/100)).result()
        pool_start = perf_counter()-t
        with CUDAField(pack, check, graphs=graphs) as prop:
            env = WiWoMAEnv(world, prop, workers=pool, resident=resident)
            t = perf_counter()
            pilot = env.reset()
            reset_s = perf_counter()-t
            assert pilot["partial_csi"].shape == (40,4,8)
            equivalence = None
            if resident:
                s = env.world.state()
                ref = env.get_full_channel()[None]
                partial, reward = prop.observe([s])
                phase_error = float(np.max(abs(partial-ref[:, :, :4, ::8])))
                reward_error = float(np.max(abs(reward-communication(ref))))
                np.testing.assert_allclose(partial, ref[:, :, :4, ::8], rtol=1e-6,atol=1e-11)
                np.testing.assert_allclose(reward, communication(ref), rtol=1e-6,atol=1e-5)
                equivalence = dict(observation_max_abs=phase_error, gpu_CPU_reward_max_abs=reward_error)
            before = env.clone_state()
            cases = {}
            for n in (1,8,32,128):
                samples = []
                env.batch_step(actions[:n])
                for _ in range(repeats):
                    res = env.batch_step(actions[:n])
                    assert len(res) == n and len({x[2]["time_s"] for x in res}) == 1
                    assert encode(before) == encode(env.clone_state())
                    samples.append(env.profile)
                cases[str(n)] = dict(samples=samples, wall_s=timing_summary([x["wall_s"] for x in samples]),
                                     throughput=n/median(x["wall_s"] for x in samples))
            # Actual causal motion across a vehicle boundary. Stage-gated
            # short smoke, separate from a reference-validated long rollout.
            chain = []
            recent = None
            for i in range(6):
                t = perf_counter()
                obs, reward, info = env.step(actions[i])
                if recent is not None and obs["time_s"] <= recent:
                    raise ValueError("The environment failed to advance physical time")
                recent = obs["time_s"]
                chain.append(dict(time_s=obs["time_s"], proxy_MRT_sumrate=reward,
                                  wall_s=perf_counter()-t, all_finite=bool(np.isfinite(env.get_full_channel()).all())))
            result = dict(graphs=graphs, gpu_resident_observations=resident, numerical=equivalence,
                          scene_setup_s=setup, pool_init_s=pool_start, cuda_process_init_s=prop.cold_s,
                          worker=prop.receipt, reset_observation_s=reset_s,
                          no_label_RT_at_runtime=True, online_native_states=env.native_state_queries,
                          cases=cases, short_causal_rollout=chain)
    write_json(out,result)


def stress(pack, check, out, steps, graphs=False, resident=False):
    import resource

    from dcn_capture import read
    from dcn_fit_summary import timing_summary
    from pnwo_cir_capture import STUDY
    from pnwo_cir_mechanics import SharedWorld, bank
    from pnwo_dynamic_corpus import ASSETS, DynamicScenes
    from wiwo_ma.neural_sim_v3.native import write_json

    if out.exists():
        raise FileExistsError(out)
    group = next(g for g in read(STUDY / "plan.json")["groups"] if g["id"] == "v3-00-pre_entry")
    scene = DynamicScenes(ASSETS, "full64")
    cfg = scene.configuration(group)
    world = SharedWorld(cfg, scene.vehicle)
    dt = cfg["timing"]["mechanics_dt_s"]
    if steps * dt > cfg["timing"]["duration_s"] + 1e-8:
        raise ValueError("Requested continuous run exceeds the archived route horizon")
    actions = bank(cfg)
    times, memory, movement = [], [], []
    started = perf_counter()
    with CUDAField(pack, check, graphs=graphs) as prop:
        env = WiWoMAEnv(world, prop, horizon=dt, resident=resident)
        env.reset()
        before = perf_counter()
        earlier = None
        for i in range(steps):
            cmd = actions[(13*i//47) % len(actions)] if i % 47 == 0 else []
            t = perf_counter()
            obs, reward, info = env.step(cmd)
            times.append(perf_counter()-t)
            actual = obs["partial_csi"] if resident else env.get_full_channel()
            assert np.isfinite(reward)
            assert actual.shape == ((40,4,8) if resident else (40,64,64))
            if resident and (i+1) % 100 == 0:
                expected = env.get_full_channel()
                assert expected.shape == (40,64,64)
                np.testing.assert_allclose(expected[:, :4, ::8], actual, rtol=1e-6, atol=1e-11)
            if earlier is not None:
                movement.append(float(np.max(abs(actual - earlier))))
            earlier = actual
            if (i+1) % 100 == 0 or i+1 == steps:
                memory.append(dict(step=i+1, time_s=info["time_s"],
                                   cpu_self_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                   cuda_peak_allocated=prop.profile["peak_allocated_bytes"],
                                   cuda_peak_reserved=prop.profile["peak_reserved_bytes"]))
                print("continuous",i+1,info["time_s"],flush=True)
        wall = perf_counter()-before
        result = dict(steps=steps,graphs=graphs,resident=resident,change_sample="partial" if resident else "full",
                      simulated_start_s=0.,simulated_end_s=world.time,wall_s=wall,
                      setup_and_reset_s=before-started,steps_per_s=steps/wall,latency_s=timing_summary(times),
                      memory=memory,nonzero_channel_updates=sum(x>0 for x in movement),
                      no_rt_calls=env.native_state_queries==0, max_change=float(max(movement, default=0.)),
                      scope="Structural stress on observed vehicle route; no long-horizon reference labels.")
    write_json(out,result)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("serve","benchmark","stress"))
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--checkpoint",type=Path, required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--graphs",action="store_true")
    p.add_argument("--resident",action="store_true")
    a = p.parse_args()
    if a.command == "serve":
        serve(a.pack,a.checkpoint,a.graphs)
    elif a.command == "benchmark":
        evaluate(a.pack,a.checkpoint,a.out,a.repeats,a.graphs,a.resident)
    else:
        stress(a.pack,a.checkpoint,a.out,a.steps,a.graphs,a.resident)


if __name__ == "__main__":
    main()
