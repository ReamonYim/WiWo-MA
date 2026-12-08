"""Diagnose teacher-conditioned transitions and continuous anchor correction."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dcn4_city import read, write_json
from ssnaes_evaluate import quant, score
from ssnaes_model import delta_scale, run_field, sq
from ssnaes_physics import OUT
from ssnaes_train import episode, load


def continuous_correction(pack, absolute, cir, retained, f, initial):
    # Transfer the calibrated scene mismatch to the current endpoint using
    # the same dominant physical phase as the initial-CIR baseline.
    phase = delta_scale(retained-retained[:1],f)
    anchored = absolute + (initial-absolute[0])*phase
    actor_travel = (pack[:,624:627]-pack[:1,624:627]).norm(dim=-1)
    a = (-actor_travel).expm1().neg().to(cir.real.dtype)
    return cir+(anchored-cir)*a[:,None,None,None]


@torch.inference_mode()
def run(out):
    target = out / "transition-audit.json"
    if target.exists():
        raise FileExistsError(target)
    device = torch.device("cuda:0")
    a, r, _, _, ck = load(out,12,device)
    results = {}
    for rec in read(out / "dataset/manifest.json")["episodes"]:
        if rec["split"] == "train":
            continue
        args, truth = episode(out,rec,device)
        length = rec["steps"]
        args = (*[v[:length] for v in args[:-1]],args[-1])
        pack, absolute, cir, retained, _, frequencies = args
        truth = truth[:length]
        teacher = run_field(r,a,*args,ck["nominal"],method="recurrent",initial=truth[0],truth=truth,teacher=True)
        # A teacher-conditioned increment starts at the true previous state.
        # Differencing consecutive teacher predictions measures another quantity.
        error = sq(teacher[1:]-truth[1:]).sum((1,2,3))
        energy = sq(truth[1:]-truth[:-1]).sum((1,2,3))
        correction = continuous_correction(pack,absolute,cir,retained,frequencies,truth[0])
        p = pack[:,:192].unflatten(-1,(64,3))
        rho = (p-p[:1]).norm(dim=-1)
        step = (p[1:]-p[:-1]).norm(dim=-1)
        event = (pack[:,624:627]-pack[:1,624:627]).norm(dim=-1)
        results[rec["id"]] = dict(split=rec["split"],kind=rec["kind"],
            endpoint_displacement_max_m=float(rho.max()),endpoint_step_displacement_max_m=float(step.max()),
            vehicle_displacement_max_m=float(event.max()),native_near_zero_delta=int((energy<5e-7).sum()),
            teacher_conditioned_delta_NMSE=quant(error/energy.clamp_min(1e-24)),
            teacher_conditioned_delta_absolute_error=quant(error),
            continuous_anchored_scene_correction=score(correction,truth))
    write_json(target, dict(episodes=results,
        reference="Raw native. Teacher diagnostic uses previous H only. Derived corrections use only H0 and actual current poses.",
        correction="Fixed 1 m exponential fade-in versus net actor displacement, no validation fitting, post-freeze exploratory."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
