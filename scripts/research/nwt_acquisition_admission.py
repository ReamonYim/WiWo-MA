"""Bind a current native CUDA smoke and its verified payload to one acquisition."""

from importlib import metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from nwt_group_store import sha_file
from nwt_native_results import audit_smoke, load_json
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import ROOT

NATIVE_SOURCE = "src/wiwo_ma/platform/native_rt.py"
REQUIRED_SMOKE_SOURCES = {
    NATIVE_SOURCE,
    "configs/platform/reflector.json",
    "assets/reflector.xml",
    "assets/reflector.obj",
    "scripts/research/nwt_native_worker",
    "src/wiwo_ma/platform/config.py",
    "src/wiwo_ma/platform/path_capture.py",
    "src/wiwo_ma/platform/physics.py",
    "src/wiwo_ma/platform/polarized_paths.py",
    "src/wiwo_ma/neural_sim_v3/__main__.py",
    "src/wiwo_ma/neural_sim_v3/native.py",
    "src/wiwo_ma/neural_sim_v3/protocol.py",
}
SOFTWARE = ("sionna-rt", "mitsuba", "drjit")
PROOF = "native-admission.json"
SMOKE_POINTER = "smoke-current.json"


def smoke_binding(folder):
    folder = folder.resolve()
    run = load_json(folder / "run.json")
    if not REQUIRED_SMOKE_SOURCES <= run["sources"].keys():
        raise ValueError(
            "CUDA smoke lacks required current source and fixture bindings"
        )
    cases = load_json(folder / "completed-states.json")
    if {case["tag"] for case in cases} != {"los", "slab"}:
        raise ValueError("Admission requires the completed LOS and slab cases")
    versions = {name: metadata.version(name) for name in SOFTWARE}
    # audit_smoke rechecks every declared source hash and all channel/path payloads.
    audit = audit_smoke(folder)
    if audit["host"] != platform.node() or audit["versions"] != versions:
        raise ValueError("CUDA smoke must use this worker host and SDK versions")
    return dict(
        directory=str(folder),
        run_sha256=audit["run_sha256"],
        runtime_sha256=audit["runtime_sha256"],
        commit_sha256=audit["commit_sha256"],
        native_rt_sha256=run["sources"][NATIVE_SOURCE],
        sdk_backend=audit["sdk_backend"],
        versions=audit["versions"],
        gpu=audit["gpu_selection"],
        analytical_nmse={
            name: case["comparison"]["V1_and_V3_smoke_operator"]["nmse"]
            for name, case in audit["cases"].items()
        },
        cir_to_cfr_nmse={
            name: case["CIR_to_CFR"]["nmse"] for name, case in audit["cases"].items()
        },
    )


def ensure_smoke(root, gpu, seconds):
    """Run only the two calibration states when a current receipt is unavailable."""
    pointer = root / SMOKE_POINTER
    if pointer.is_file():
        prior = load_json(pointer)
        if prior["native_rt_sha256"] == sha_file(ROOT / NATIVE_SOURCE):
            binding = smoke_binding(Path(prior["directory"]))
            if binding != prior:
                raise ValueError("Selected CUDA smoke receipt changed on disk")
            return binding

    folder = root / "smoke-attempts" / f"{time.time_ns()}-gpu-{gpu}"
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES=str(gpu), WIWO_NWT_PYTHON=sys.executable
    )
    subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/research/nwt_native_worker"),
            "smoke",
            str(folder),
            str(seconds),
        ],
        env=env,
        cwd=ROOT,
        check=True,
    )
    binding = smoke_binding(folder)
    write_json(pointer, binding)
    return binding


def execution_sources(worker_script):
    worker_dir = Path(__file__).resolve().parent
    return {
        "runner": sha_file(worker_script),
        "scheduler": sha_file(worker_dir / "nwt_production.py"),
        "writer": sha_file(worker_dir / "nwt_group_store.py"),
        "admission": sha_file(Path(__file__).resolve()),
        "native_rt": sha_file(ROOT / NATIVE_SOURCE),
    }


def bind_acquisition(root, plan_sha256, smoke, worker_script):
    """Called under the scheduler lock, before any GPU lane is launched."""
    path = root / PROOF
    proof = dict(
        schema="wiwo-native-acquisition-admission-1",
        plan_sha256=plan_sha256,
        smoke=smoke_binding(smoke),
        sources=execution_sources(worker_script),
    )
    if proof["smoke"]["native_rt_sha256"] != proof["sources"]["native_rt"]:
        raise ValueError("Native solver source changed during CUDA smoke admission")
    if path.exists():
        if load_json(path) != proof:
            raise ValueError(
                "This acquisition is already bound to a different smoke or source version"
            )
    else:
        if any((root / "groups").glob("*/*/*/receipt.json")):
            raise ValueError(
                "Existing committed groups lack a matching acquisition admission"
            )
        write_json(path, proof)
    return sha_file(path)


def verify_lane_admission(root, execution, plan_sha256, worker_script):
    path = root / PROOF
    if sha_file(path) != execution["native_admission_sha256"]:
        raise ValueError("Native acquisition admission changed after assignment")
    proof = load_json(path)
    if (
        proof["plan_sha256"] != plan_sha256
        or proof["sources"] != execution_sources(worker_script)
        or proof["smoke"]["native_rt_sha256"] != proof["sources"]["native_rt"]
    ):
        raise ValueError(
            "Worker source or frozen plan differs from native acquisition admission"
        )
    if smoke_binding(Path(proof["smoke"]["directory"])) != proof["smoke"]:
        raise ValueError("Worker received a different CUDA smoke receipt")
