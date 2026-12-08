"""Private research commands for N-WIF and the native runtime gate."""
import argparse
import json
from pathlib import Path

from wiwo_ma.platform.config import ROOT


def main():
    root = ROOT/"artifacts/neural_sim_v2"
    root.mkdir(parents=True,exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task",required=True)
    sub.add_parser("calibrate")
    sub.add_parser("vehicle")
    sub.add_parser("city-benchmark")
    native_city = sub.add_parser("city-native-gate")
    native_city.add_argument("--accept-unverified-vehicle-bindings",action="store_true")
    build = sub.add_parser("build-visibility")
    build.add_argument("--out",default=str(root/"libvisibility.so"))
    cached = sub.add_parser("cached-baseline")
    cached.add_argument("dataset")
    cached.add_argument("--engineering-reference",action="store_true")
    parity = sub.add_parser("city-visibility-parity")
    parity.add_argument("--library",default=str(root/"libvisibility.so"))
    roll = sub.add_parser("rollout")
    roll.add_argument("--checkpoint",required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("dataset")
    fit.add_argument("--engineering-reference",action="store_true")
    fit.add_argument("--out",required=True)
    fit.add_argument("--nodes",type=int,default=24)
    bench = sub.add_parser("benchmark")
    bench.add_argument("--checkpoint")
    gen = sub.add_parser("generate-native")
    gen.add_argument("--out",required=True)
    args = parser.parse_args()
    if args.task=="calibrate":
        from .native import calibration
        result = calibration(root/"calibration.json")
        print(json.dumps(result,indent=2))
        if result["status"]!="passed":
            raise SystemExit(2)
    elif args.task=="vehicle":
        from .town import compile_vehicle
        print(json.dumps(compile_vehicle(root/"town"),indent=2))
    elif args.task=="fit":
        from .train import run
        run(args.dataset,args.out,allow_engineering=args.engineering_reference,nodes=args.nodes)
    elif args.task=="city-benchmark":
        from .bench import city_measure
        print(json.dumps(city_measure(root/"town",root/"city-benchmark.json"),indent=2))
    elif args.task=="build-visibility":
        from .visibility import build_library
        build_library(args.out)
    elif args.task=="cached-baseline":
        from .cached import evaluate_cache
        evaluate_cache(args.dataset,root/"cached-planes.json",args.engineering_reference)
    elif args.task=="city-visibility-parity":
        from .bench import verify_compiled_city
        print(json.dumps(verify_compiled_city(root/"town",args.library,root/"city-visibility-parity.json"),indent=2))
    elif args.task=="rollout":
        from .bench import rollout
        rollout(root/"rollout.json",ROOT/"configs/neural_sim/pilot.json",args.checkpoint)
    elif args.task=="benchmark":
        from .bench import benchmark
        print(json.dumps(benchmark(root/"benchmark.json",ROOT/"configs/neural_sim/pilot.json",
                                   checkpoint=args.checkpoint),indent=2))
    else:
        gate = root/"calibration.json"
        if not gate.exists() or json.loads(gate.read_text())["status"]!="passed":
            raise SystemExit("The native Sionna CPU calibration must pass first.")
        if args.task=="generate-native":
            from wiwo_ma.neural_sim.pilot import generate
            generate(ROOT/"configs/neural_sim_v2/native-pilot.json",args.out,"sionna_cpu")
        else:
            if not args.accept_unverified_vehicle_bindings:
                raise SystemExit("City cost gate uses documented unverified vehicle part bindings. Review the receipt and opt in.")
            from .native import city_gate
            print(json.dumps(city_gate(root/"town",root/"native-town-cost.json"),indent=2))


if __name__=="__main__":
    main()
