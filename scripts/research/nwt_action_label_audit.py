"""Measure which frozen training examples admit the proposal's paired target."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from nwt_accel_pipeline import atomic_json, digest
from nwt_production import RUN_ROOT, read_schedule
from wiwo_ma.neural_sim_v2.train import percentiles


def audit(root):
    sources={}
    outputs={}
    noise=max(1e-16,10*read_schedule()["repeat_floor"])
    for scale in ("reduced","full64"):
        for fold in ("train","validation"):
            path=root/"merged"/scale/fold/"native.h5"
            records=[]
            with h5py.File(path,"r") as file:
                if file.attrs["split"]!=fold or not file.attrs["complete"]:
                    raise ValueError(f"Invalid frozen fold {path}")
                sources[str(path)]=digest(path)
                for label,group in file.items():
                    h0=group["control"]["H"][:]
                    norm0=max(float(np.sum(abs(h0)**2)),1e-30)
                    for tag,block in group.items():
                        if tag=="control":
                            continue
                        h=block["H"][:]
                        delta=float(np.sum(abs(h-h0)**2))
                        norm=max(float(np.sum(abs(h)**2)),1e-30)
                        path_labels="path_tables" in block and any(len(table["delay_s"])>0 for table in block["path_tables"].values())
                        records.append(dict(group=label,action=tag,relative_to_control=delta/norm0,
                                            relative_to_action=delta/norm,has_native_path_labels=bool(path_labels),
                                            passes_pair_threshold=bool(delta>1e-8*norm),passes_archived_repeat_floor=bool(delta/norm0>noise)))
            def metrics(rows):
                labeled=[r for r in rows if r["has_native_path_labels"]]
                return dict(paired_states=len(rows),path_labeled=len(labeled),
                            above_pair_gate_among_path_labeled=sum(r["passes_pair_threshold"] for r in labeled),
                            above_repeat_floor_but_below_pair_gate_among_path_labeled=sum(
                                r["passes_archived_repeat_floor"] and not r["passes_pair_threshold"] for r in labeled),
                            above_repeat_floor=sum(r["passes_archived_repeat_floor"] for r in rows),
                            relative_energy=percentiles([r["relative_to_control"] for r in rows]))
            buckets=defaultdict(list)
            for r in records:
                buckets[r["action"]].append(r)
            outputs[f"{scale}/{fold}"]=dict(total=metrics(records),by_action={tag:metrics(rows) for tag,rows in buckets.items()},
                                             rows=records)
    return dict(scope="Frozen train/validation labels only. Path label presence is an upper count before candidate-support matching.",
                reference_threshold=noise,proposal_pair_relative_energy_threshold=1e-8,scales=outputs,sources=sources)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=RUN_ROOT)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    if a.out.exists():
        parser.error("Use a new output report path")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(a.out,audit(a.root))
