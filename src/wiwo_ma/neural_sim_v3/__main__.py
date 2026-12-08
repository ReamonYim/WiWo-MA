"""Host-side calibration entry point. Importing and auditing need no SDK backend."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

from wiwo_ma.platform.config import ROOT
from .native import (SCHEMA, Capture, audit_host, digest, initialize_cuda, ma_run,
                     smoke_run, town_run, write_json)


def workspace_path(value):
    path = Path(value).resolve()
    if not path.is_relative_to(ROOT) or path==ROOT:
        raise argparse.ArgumentTypeError("Use a research output path inside the checkout")
    return path


def safe_output(folder):
    # Keep every attempt independent, including partial or failed runs.
    namespace = ROOT/"artifacts/neural_sim_v3"
    if not folder.is_relative_to(namespace) or folder==namespace:
        raise ValueError(f"Choose a new run directory under {namespace}")
    folder.mkdir(parents=True,exist_ok=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("runtime","preflight","smoke","town","ma","analyze"))
    parser.add_argument("--out",type=workspace_path,required=True)
    parser.add_argument("--assets",type=workspace_path,default=ROOT/"artifacts/neural_sim_v3/town-assets")
    parser.add_argument("--native-input",type=workspace_path)
    parser.add_argument("--max-seconds",type=int,default=180)
    args = parser.parse_args()
    if not 1<=args.max_seconds<=3600:
        parser.error("--max-seconds must be within 1–3600")
    safe_output(args.out)
    if args.stage=="runtime":
        write_json(args.out/"runtime.json",audit_host())
        return 0
    if args.stage=="preflight":
        from wiwo_ma.neural_sim_v2.town import compile_vehicle
        from .vehicle import preflight
        compile_vehicle(args.out)
        preflight(args.out,args.out/"material-audit.json")
        return 0
    if args.stage=="analyze":
        from .analysis import analyze_folder
        if args.native_input is None:
            parser.error("--native-input is required for analyze")
        write_json(args.out/"analysis.json",analyze_folder(args.native_input))
        return 0

    audit = audit_host()
    write_json(args.out/"runtime.json",audit)
    src = ROOT/"src/wiwo_ma"
    config_files = [ROOT/name for name in ("configs/platform/reflector.json",
                    "assets/reflector.xml", "assets/reflector.obj", "scripts/research/nwt_native_worker")]
    dependencies = [src/name for name in ("mechanics.py", "scene.py", "platform/physics.py",
                    "platform/native_rt.py", "platform/path_capture.py", "platform/polarized_paths.py",
                    "platform/config.py", "platform/itu_catalog.py", "neural_sim_v2/town.py",
                    "neural_sim/wave.py", "neural_sim/operators.py", "neural_sim/geometry.py")]
    paths = [*config_files, *dependencies, *sorted((src/"neural_sim_v3").glob("*.py"))]
    receipt = dict(schema=SCHEMA, stage=args.stage, status="started",
                   sources={str(p.relative_to(ROOT)):digest(p) for p in paths})
    write_json(args.out/"run.json",receipt)
    start = time.monotonic()

    def budget():
        if time.monotonic()-start>=args.max_seconds:
            raise TimeoutError("Worker wall budget exhausted")
        if sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())>256*1024**2:
            raise RuntimeError("Worker exceeded diagnostic disk cap")
        if shutil.disk_usage(args.out).free<256*1024**2:
            raise RuntimeError("Insufficient disk space for diagnostic path capture")

    capture = Capture(args.out,budget)
    try:
        budget()
        receipt["mitsuba_variant"] = initialize_cuda(audit)
        if args.stage!="smoke":
            if args.native_input is None:
                raise ValueError("Provide the successful smoke run via --native-input")
            prior = json.loads((args.native_input/"run.json").read_text())
            if (prior.get("schema")!=SCHEMA or prior.get("stage")!="smoke" or prior.get("status")!="completed"
                    or prior.get("native_states")!=2 or prior.get("sources")!=receipt["sources"]):
                raise ValueError("Smoke must have passed with the same frozen source/config hashes")
            previous_runtime = json.loads((args.native_input/"runtime.json").read_text())
            keys = ("host","runtime_versions","cuda_visible_devices")
            if any(previous_runtime.get(k)!=audit.get(k) for k in keys):
                raise ValueError("Smoke must have passed on this worker host/backend/device")
            receipt["smoke_receipt_sha256"] = digest(args.native_input/"run.json")
        if args.stage=="smoke":
            smoke_run(capture)
        elif args.stage=="ma":
            ma_run(capture)
        else:
            town_run(capture,args.assets)
        receipt["status"] = "completed"
    except Exception as exc:
        receipt.update(status="blocked_or_failed",error=f"{type(exc).__name__}: {exc}")
        print(receipt["error"],file=sys.stderr)
    finally:
        receipt.update(native_states=len(capture.records),wall_seconds=time.monotonic()-start)
        write_json(args.out/"run.json",receipt)
    return 0 if receipt["status"]=="completed" else 2


if __name__=="__main__":
    raise SystemExit(main())
