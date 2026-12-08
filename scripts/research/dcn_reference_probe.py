"""Bounded paired reference probe on already-open static validation states."""

from argparse import ArgumentParser
from copy import deepcopy
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn_capture import OUT, read, verify
from dcn_data import static_index
from nwt_cost_probe import solve
from nwt_native_results import admitted_run
from pnwo_dynamic_corpus import DEFAULT_ROOT
from wiwo_ma.neural_sim_v3.native import audit_host, digest, initialize_cuda, write_json
from wiwo_ma.platform.config import fingerprint, validate
from wiwo_ma.platform.native_rt import NativeRT


def power(x):
    return float(np.sum(abs(x)**2))


def nmse(a, b):
    return power(a-b)/max(power(b), 1e-30)


def run(out, samples):
    root = out / f"reference-static-{samples}"
    root.mkdir(exist_ok=True)
    smoke = read(DEFAULT_ROOT / "smoke-current.json")
    smoke_path = Path(smoke["directory"])
    assert digest(smoke_path / "run.json") == smoke["run_sha256"]
    admitted_run(smoke_path, "smoke", 2)
    records = [x for x in static_index(out) if x[2] == "validation"]
    assert len(records) == 4
    engine = None
    started = perf_counter()
    result = dict(records=[], source_plan=digest(out / "plan.json"), budget=samples,
                  variant=initialize_cuda(audit_host()), gpu=os.environ["CUDA_VISIBLE_DEVICES"])

    def check():
        if perf_counter()-started >= 900:
            raise TimeoutError("Static reference probe wall-clock cap")
        if engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA) > 24 * 2**30:
            raise RuntimeError("Static reference probe CUDA allocator cap")

    hs, refs = [], []
    try:
        for origin, state, _, group, arm in records:
            native = deepcopy(read(origin / "native-config.json"))
            native["rt"]["samples_per_src"] = samples
            native = validate(native)
            if engine is None:
                t = perf_counter()
                engine = NativeRT(native, check_budget=check)
                result["scene_init_s"] = perf_counter()-t
            else:
                engine.config = native
            target = root / arm
            if target.exists():
                evidence = read(target/"receipt.json")
                verify(target, evidence, read(origin/"receipt.json")["physical_sha256"], result["source_plan"])
            else:
                source = dict(state, configuration_sha256=fingerprint(native))
                temporary = root / f".{arm}-{os.getpid()}"
                evidence, _ = solve(engine, source, native, temporary, True, check)
                evidence.update(configuration_sha256=fingerprint(native),
                                plan_sha256=result["source_plan"],
                                physical_sha256=read(origin/"receipt.json")["physical_sha256"])
                write_json(temporary/"receipt.json",evidence)
                write_json(temporary/"physical-state.json",state)
                temporary.rename(target)
            with np.load(target/"channel.npz",allow_pickle=False) as f, np.load(origin/"channel.npz",allow_pickle=False) as g:
                hs.append(f["H"])
                refs.append(g["H"])
            row = dict(arm=arm,nmse_to_100k=nmse(hs[-1],refs[-1]),
                       csi_max_abs_to_100k=float(np.max(abs(hs[-1]-refs[-1]))), **evidence)
            result["records"].append(row)
            print(arm, row["nmse_to_100k"], flush=True)
        result["pairs"] = [
            dict(arm=row["arm"],delta_nmse_to_100k=nmse(h-hs[0],g-refs[0]),
                 delta_energy_100k=power(g-refs[0]),delta_energy_high=power(h-hs[0]))
            for row,h,g in zip(result["records"][1:],hs[1:],refs[1:],strict=True)]
        result["status"] = "completed"
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if engine:
            engine.close()
        result["wall_s"] = perf_counter()-started
        write_json(root/"run.json",result)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--samples",type=int,default=200000)
    a=p.parse_args()
    run(a.out,a.samples)
