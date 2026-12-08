"""Fit both proposal capacities, then compare them on the frozen native test fold."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from nwt_group_store import sha_file
from nwt_production import P, RUN_ROOT, read_schedule
from wiwo_ma.neural_sim_v3.native import write_json

HERE = Path(__file__).resolve().parent


def run(script, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], env=env, check=True)


def hashes(folder, files):
    return {name: sha_file(folder / name) for name in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUN_ROOT)
    parser.add_argument("--scale", choices=("reduced", "full64"), default="reduced")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(P) or root == P or args.epochs < 1:
        parser.error("Provide a private corpus directory under production-01 and positive epochs")

    merged = root / "merged"
    corpus = json.loads((merged / "manifest.json").read_text())
    if (corpus["n_groups"], corpus["states"], corpus["path_labeled_states"]) != (84, 504, 269):
        raise ValueError("Require the verified release of the whole 504-state corpus")
    data = merged / args.scale
    folds = {split: data / split for split in ("train", "validation", "test")}
    # A recorded test digest is sufficient to bind this fit. The test HDF5
    # contents are first opened by the evaluator, after both fits complete.
    fold_hashes = {name: corpus["folds"][f"{args.scale}/{name}"]["merged_h5_sha256"] for name in folds}
    train_inputs = ("--train", folds["train"], "--validation", folds["validation"])
    for name in ("train", "validation"):
        if sha_file(folds[name] / "native.h5") != fold_hashes[name]:
            raise ValueError(f"Invalid merged {name} fold digest")

    out = root / "models" / args.scale / f"seed-{args.seed}-epochs-{args.epochs}"
    manifest = out / "protocol.json"
    schedule = read_schedule()
    protocol = dict(
        scale=args.scale, seed=args.seed, epochs=args.epochs, capacities=["100k", "1m"],
        folds=fold_hashes, repeat_floor_for_cost_poses=schedule["repeat_floor"],
        scripts=hashes(HERE, ("nwt_proposal.py", "nwt_proposal_eval.py", "nwt_post.py")),
    )
    out.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("Training protocol changed. Use a distinct seed or run directory")
    else:
        write_json(manifest, protocol)

    fitted = {}
    for capacity in protocol["capacities"]:
        fit = out / capacity
        if not fit.exists():
            stage = out / f"{capacity}.staged-{os.getpid()}"
            print(f"Fitting {capacity} proposal on {args.scale}", flush=True)
            run("nwt_proposal.py", "fit", *train_inputs, "--capacity", capacity,
                "--epochs", args.epochs, "--seed", args.seed, "--out", stage)
            fit_hashes = hashes(stage, ("proposal.npz", "receipt.json"))
            write_json(stage / "fit-hashes.json", fit_hashes)
            stage.rename(fit)
        fit_hashes = hashes(fit, ("proposal.npz", "receipt.json"))
        if fit_hashes != json.loads((fit / "fit-hashes.json").read_text()):
            raise ValueError(f"Checkpoint digest mismatch for {capacity}")
        fitted[capacity] = fit_hashes
    if sha_file(folds["test"] / "native.h5") != fold_hashes["test"]:
        raise ValueError("Invalid merged test fold digest")

    evaluation = {}
    for capacity in protocol["capacities"]:
        report = out / f"{capacity}-test.json"
        if not report.exists():
            stage = out / f"{capacity}-test.staged-{os.getpid()}.json"
            print(f"Evaluating {capacity} and matched baselines on independent {args.scale} test", flush=True)
            run("nwt_proposal_eval.py", *train_inputs, "--test", folds["test"],
                "--proposal", out / capacity, "--direct-epochs", args.epochs,
                "--noise-floor", schedule["repeat_floor"], "--out", stage)
            stage.rename(report)
        summary = json.loads(report.read_text())
        evaluation[capacity] = {
            "sha256": sha_file(report),
            "test_groups": summary["distinct_test_groups"],
            "models": {
                name: {key: row[key] for key in ("CSI_nmse", "delta_nmse", "decisions_regret", "channel_query_s")}
                for name, row in summary["results"].items()
            },
        }
    write_json(out / "summary.json", dict(fits=fitted, test=evaluation))
    print(out / "summary.json")


if __name__ == "__main__":
    main()
