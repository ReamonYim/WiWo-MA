"""AC-NES research experiment entry point."""
import argparse
import json
import h5py
import numpy as np
from pathlib import Path
from time import perf_counter

from wiwo_ma.platform.config import load
from wiwo_ma.platform.storage import CSIReader
from .pilot import LABELS, generate
from .experiment import DEFAULT_MODELS, evaluate_checkpoint, rates, run
from .simulator import NeuralSimulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--spec",default="configs/neural_sim/pilot.json")
    gen.add_argument("--output",required=True)
    gen.add_argument("--labels",choices=LABELS,default="sionna_cpu")
    train = commands.add_parser("train")
    train.add_argument("--data",required=True)
    train.add_argument("--spec",default="configs/neural_sim/pilot.json")
    train.add_argument("--out",required=True)
    train.add_argument("--models",nargs="+",default=DEFAULT_MODELS)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--data",required=True)
    evaluate.add_argument("--checkpoint",required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("--config",default="configs/platform/reflector.json")
    demo.add_argument("--checkpoint")
    demo.add_argument("--duration",type=float,default=.2)
    demo.add_argument("--queries",type=int,default=1)
    rollout = commands.add_parser("rollout")
    rollout.add_argument("--data",required=True)
    rollout.add_argument("--checkpoint",required=True)
    rollout.add_argument("--split",default="test_joint")
    inspect = commands.add_parser("inspect-native")
    inspect.add_argument("dataset")
    args = parser.parse_args()
    if args.command=="generate":
        generate(args.spec,args.output,args.labels)
    elif args.command=="train":
        run(args.data,args.spec,args.out,args.models)
    elif args.command=="evaluate":
        print(json.dumps(evaluate_checkpoint(args.data,args.checkpoint),indent=2,allow_nan=False))
    elif args.command=="rollout":
        with h5py.File(args.data,"r") as source:
            group = next((g for g in source.values() if g.attrs["split"]==args.split),None)
            if group is None:
                raise ValueError("Unknown dataset split")
            config = json.loads(group.attrs["config"])
            actions = json.loads(group.attrs["actions"])
            names = json.loads(group.attrs["action_names"])
            target = group["H"][:]
            duration = json.loads(source.attrs["spec_json"])["duration_s"]
            label_source = source.attrs["label_source"]
        engine = NeuralSimulator(args.checkpoint)
        start = engine.reset(config)
        predictions = engine.evaluate_actions(start,actions,duration_s=duration)
        estimated = [rates(response["H"])[0] for _,response in predictions]
        choice = int(np.argmax(estimated))
        oracle = [rates(label)[0] for label in target]
        future = engine.step(predictions[choice][0],duration_s=.2)
        channel = engine.predict_channel(future)
        print(json.dumps(dict(split=args.split,source=label_source,candidates=names,
              selected=names[choice],selected_oracle_rate=oracle[choice],regret=max(oracle)-oracle[choice],
              first_timestamp=predictions[choice][0].physical["timestamp"],second_timestamp=channel["physical_timestamp"],
              channel_shape=list(channel["H"].shape),branch_timings=[h["timing_seconds"] for _,h in predictions]),indent=2))
    elif args.command=="inspect-native":
        path = Path(args.dataset)
        reader = CSIReader(path)
        frame = reader.frame(0,verify=True)
        result = frame["result"]
        print(json.dumps(dict(complete=reader.complete,frames=reader.count,
                  shape=list(frame["H"].shape),label_source=result.get("label_source"),
                  first_timestamp=float(reader.timestamps[0]),file_bytes=path.stat().st_size)))
    else:
        start = perf_counter()
        engine = NeuralSimulator(args.checkpoint)
        initial = engine.reset(load(args.config))
        init_time = perf_counter()-start
        stats = []
        for _ in range(args.queries):
            value = engine.predict_channel(initial)
            stats.append(value["timing_seconds"])
        state = engine.step(initial,duration_s=args.duration)
        changed = engine.predict_channel(state)
        print(json.dumps(dict(shape=list(value["H"].shape),rx_valid=value["rx_valid"].tolist(),
                              context=changed["calibration_scope"],initialization_seconds=init_time,
                              initial_timing_seconds=stats,later_timestamp=state.physical["timestamp"],
                              later_timing_seconds=changed["timing_seconds"]),indent=2))


if __name__=="__main__":
    main()
