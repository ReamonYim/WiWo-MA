"""One isolated native state with stage-level allocator accounting."""

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
from time import perf_counter

import numpy as np

from nwt_cost_probe import ProcessMemory, solve
from nwt_native_results import load_json
from nwt_production import BASE, current_bytes
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v3.native import digest, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT


class AllocatorLimit(RuntimeError):
    pass


def visible_device_telemetry():
    try:
        return subprocess.run(
            [
                "nvidia-smi",
                "--id=" + os.environ["CUDA_VISIBLE_DEVICES"],
                "--query-gpu=uuid,name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            check=True,
            timeout=3,
        ).stdout.strip()
    except (KeyError, OSError, subprocess.SubprocessError):
        return None


def offset_sampler(mi, dr, offset):
    # Mitsuba 3.9.1 independent sampler seeds PCG32 with TEA(seed, lane).
    # Rebase the physical subbatch to its lanes within the archived SDK batch.
    pcg_type = dr.cuda.ad.PCG32

    class Sampler:
        DRJIT_STRUCT = {"rng": pcg_type}

        def __init__(self):
            self.rng = pcg_type()

        def seed(self, seed, lanes):
            index = dr.arange(mi.UInt32, lanes) + offset
            seed_value = mi.UInt32(seed)
            dr.make_opaque(seed_value)
            state, sequence = mi.sample_tea_32(seed_value, index)
            self.rng.seed(mi.UInt64(state), mi.UInt64(sequence))

        def next_1d(self):
            return self.rng.next_float32()

        def next_2d(self):
            return mi.Point2f(self.next_1d(), self.next_1d())

    return Sampler()


def validate_sampler(mi, dr, cfg, chunk):
    """Compare the same original lanes, including the last TX in a batch."""
    sample_count = cfg["rt"]["samples_per_src"]
    original_chunk = cfg["rt"]["tx_device_chunk"]
    original = mi.load_dict({"type": "independent"})
    seed = cfg["rt"]["seed"]
    lanes = [
        0,
        1,
        sample_count - 1,
        (chunk - 1) * sample_count,
        chunk * sample_count - 1,
    ]
    lanes = mi.UInt32(sorted(set(lanes)))
    results = {}
    for first in range(0, original_chunk, chunk):
        offset = first * sample_count
        original.seed(seed, original_chunk * sample_count)
        sliced = offset_sampler(mi, dr, offset)
        sliced.seed(seed, chunk * sample_count)

        # Carry mutable sampler state over the same five draws per bounce as SBR.
        def step(index, sampler, result):
            first = sampler.next_1d()
            second, third = sampler.next_2d(), sampler.next_2d()
            for scalar in (first, second.x, second.y, third.x, third.y):
                selected = dr.gather(mi.Float, scalar, lanes)
                result = dr.fma(result, mi.Float(0.5), selected)
            return index + 1, sampler, result

        _, _, actual = dr.while_loop(
            state=(mi.UInt32(0), sliced, dr.zeros(mi.Float, dr.width(lanes))),
            cond=lambda index, *_: index < cfg["rt"]["max_depth"],
            body=step,
            mode="evaluated",
        )
        expected = np.zeros(dr.width(lanes), dtype=np.float32)
        for _ in range(5 * cfg["rt"]["max_depth"]):
            value = dr.gather(mi.Float, original.next_1d(), lanes + offset)
            expected = expected * np.float32(0.5) + np.asarray(value)
        # Test every draw as well, to avoid hiding a lane error in a sum.
        np.testing.assert_array_equal(np.asarray(actual), expected)
        sliced.seed(seed, chunk * sample_count)
        original.seed(seed, original_chunk * sample_count)
        for _ in range(5 * cfg["rt"]["max_depth"]):
            np.testing.assert_array_equal(
                np.asarray(dr.gather(mi.Float, sliced.next_1d(), lanes)),
                np.asarray(dr.gather(mi.Float, original.next_1d(), lanes + offset)),
            )
        results[str(first)] = dict(
            first_original_lane=offset, draws=5 * cfg["rt"]["max_depth"]
        )
    return results


class Execution:
    def __init__(self, job, workspace, dr):
        self.workspace = workspace
        self.root = Path(job["root"])
        self.dr = dr
        self.chunk = job["chunk"]
        self.cap_bytes = job["allocator_mib"] * 2**20
        self.disk_bytes = job["disk_mib"] * 2**20
        self.started = perf_counter()
        self.phase = "process_start"
        self.first_source = None
        self.memory = ProcessMemory()
        self.device_at_start = visible_device_telemetry()

    def check(self):
        if self.dr.detail.malloc_watermark(self.dr.JitBackend.CUDA) >= self.cap_bytes:
            raise AllocatorLimit(f"Dr.Jit watermark cap during {self.phase}")
        if (
            current_bytes(self.root) >= self.disk_bytes
            or shutil.disk_usage(self.root).free < 256 * 2**20
        ):
            raise RuntimeError("Native convergence disk cap or filesystem reserve")

    def mark(self, phase, first_source=None):
        self.phase = phase
        self.first_source = first_source
        row = self.snapshot()
        with (self.workspace / "memory-trace.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        self.check()

    def snapshot(self):
        return dict(
            phase=self.phase,
            first_tx_device=self.first_source,
            elapsed_s=perf_counter() - self.started,
            allocator_watermark_bytes=int(
                self.dr.detail.malloc_watermark(self.dr.JitBackend.CUDA)
            ),
            sampled_process_peak_mib=max(self.memory.samples, default=None),
        )

    def before_trace(self, engine, first, settings):
        logical_chunk = engine.config["rt"]["tx_device_chunk"]
        if self.chunk != logical_chunk:
            offset = (first % logical_chunk) * settings["samples_per_src"]
            engine.solver._candidate_generator._sampler = offset_sampler(
                engine.mi, self.dr, offset
            )
        self.mark("path_solver", first)

    def release(self, engine, first):
        # Each call reseeds the sampler. Release the previous wavefront before
        # the next call allocates its first array.
        engine.solver._candidate_generator._sampler = engine.mi.load_dict(
            {"type": "independent"}
        )
        self.dr.sync_thread()
        self.dr.flush_malloc_cache()
        self.mark("after_cache_flush", first)


def worker(job, workspace):
    def stop(*_):
        raise TimeoutError("Bounded native worker interrupted")

    signal.signal(signal.SIGTERM, stop)
    from mitsuba import set_variant

    set_variant("cuda_ad_mono_polarized")
    import drjit as dr
    import mitsuba as mi

    cfg = validate(job["config"])
    if job["chunk"] not in (1, 2, 4) or cfg["rt"]["tx_device_chunk"] != 4:
        raise ValueError(
            "This worker preserves the original four-source sampling domains"
        )
    physical_path = Path(job["physical_path"])
    if digest(physical_path) != job["physical_sha256"]:
        raise ValueError("Worker physical snapshot digest differs")
    recorded = load_json(physical_path)
    exe = Execution(job, workspace, dr)
    exe.memory.thread.start()
    engine = None
    try:
        exe.mark("initialization")
        samplers = None
        if job["chunk"] < cfg["rt"]["tx_device_chunk"]:
            if (metadata.version("mitsuba"), metadata.version("drjit")) != (
                "3.9.1",
                "1.5.0",
            ):
                raise ValueError(
                    "Split protocol requires the original Mitsuba/Dr.Jit sampler versions"
                )
            if any(
                cfg["rt"][f]
                for f in (
                    "diffuse_reflection",
                    "refraction",
                    "diffraction",
                    "edge_diffraction",
                )
            ):
                raise ValueError(
                    "Split equivalence is scoped to the frozen LOS/specular protocol"
                )
            if job.get("check_sampler"):
                exe.mark("sampler_verification")
                samplers = validate_sampler(mi, dr, cfg, job["chunk"])
                dr.sync_thread()
                dr.flush_malloc_cache()
        assets = BASE / "town-assets"
        vehicle = Vehicle(assets / "vehicle-receipt.json")
        material = part_materials(
            load_json(assets / "vehicle-receipt.json"), 2.8e9, "nominal"
        )
        engine = NativeRT(cfg, check_budget=exe.check)
        install_actor(engine, vehicle, material)
        physical = dict(
            recorded,
            actors=[
                dict(
                    a,
                    rotation_matrix=np.asarray(a["rotation_matrix"]),
                    position_m=np.asarray(a["position_m"]),
                )
                for a in recorded["actors"]
            ],
        )
        physical = expand_parts(physical, vehicle, engine.actors)
        physical["configuration_sha256"] = fingerprint(cfg)
        exe.mark("geometry")
        proof, _ = solve(
            engine, physical, cfg, workspace / "data", True, exe.check, execution=exe
        )
        exe.mark("verified_output")
        proof["execution"] = dict(
            mode="isolated-native-v1",
            logical_chunk=cfg["rt"]["tx_device_chunk"],
            physical_chunk=job["chunk"],
            rng="native" if job["chunk"] == 4 else "original_lane_PCG32",
            rng_probe=samplers,
            final=exe.snapshot(),
            device_at_start_uuid_name_total_used_free_mib=exe.device_at_start,
            worker_source_sha256=digest(Path(__file__)),
        )
        write_json(workspace / "worker-result.json", proof)
    except BaseException as error:
        snapshot = exe.snapshot()
        write_json(
            workspace / "failure.json",
            dict(
                error=f"{type(error).__name__}: {error}",
                allocator_limited=isinstance(error, AllocatorLimit)
                or any(
                    s in str(error).lower()
                    for s in ("out of memory", "cuda_error_out_of_memory")
                ),
                **snapshot,
                device_at_start_uuid_name_total_used_free_mib=exe.device_at_start,
                device_at_failure_uuid_name_total_used_free_mib=visible_device_telemetry(),
            ),
        )
        raise
    finally:
        if engine is not None:
            engine.close()
        exe.memory.stop.set()
        exe.memory.thread.join(timeout=3)
        write_json(
            workspace / "memory-samples.json",
            dict(
                samples=[
                    dict(elapsed_s=t - exe.started, process_mib=m)
                    for t, m in exe.memory.timeline
                ]
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    worker(load_json(args.job), args.job.parent)
