"""Independent antenna/phase reference, held-out greedy replay and frequency readout checks."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dcn_fit import dump, errors, forecast, rate, retrieve, runtime_load, sha, take


@torch.inference_mode()
def replay(pack, checkpoint, out, fold, compare_cpu=False):
    if out.exists():
        raise FileExistsError(out)
    dev = torch.device("cuda:0")
    atlas, model, state, obs, rows, _, stored = retrieve(pack, checkpoint, dev, (fold,))
    kind, cal, dynamic = (stored["protocol"]["kind"],stored["cal"],stored["dynamic"])
    h, coeff = forecast(atlas,model,state,cal,kind,dynamic)
    native = obs["H"]
    actual = rate(native,native).sum(-1).reshape(-1,4)
    imaginary = rate(h,h).sum(-1).reshape(-1,4)
    deployed = rate(native,h).sum(-1).reshape(-1,4)
    groups = []
    for i,f in enumerate(rows[::4]):
        choice = int(imaginary[i].argmax())
        oracle = int(actual[i].argmax())
        groups.append(dict(group=f["group"],chosen=rows[4*i+choice]["arm"],oracle=rows[4*i+oracle]["arm"],
                           proxy_rates=imaginary[i].tolist(),native_rates=actual[i].tolist(),
                           deployed_rates=deployed[i].tolist(),
                           predicted_optimism=float(imaginary[i,choice]-deployed[i,choice]),
                           native_action_regret=float(actual[i,oracle]-actual[i,choice]),
                           same_action_beam_regret=float(actual[i,choice]-deployed[i,choice]),
                           realized_total_regret=float(actual[i,oracle]-deployed[i,choice]),
                           delta_true_reward=float(deployed[i,choice]-deployed[i,0])))
    resolution = None
    if coeff is not None:
        frequencies = {}
        gain, length, _ = atlas.operands(state,interaction=kind!="additive")
        for step in (2,4):
            idx = torch.arange(0,64,step,device=dev)
            direct = ((gain*coeff)[...,None]*atlas.phase(length,atlas.offsets[idx])).sum(-2).to(h.dtype)
            difference = float((direct-h[...,idx]).abs().max())
            frequencies[str(len(idx))] = dict(max_abs_vs_64=difference,
                                             CSI_NMSE_median=float(errors(direct,native[...,idx]).median()))
        resolution = dict(sampled_tones=frequencies, unchanged_band_definition=True,
                          scope="Interleaved tones of the frozen native 64-tone grid. No new carrier or wider band.")
    parity = None
    if compare_cpu:
        cpu = torch.device("cpu")
        a,m,archive = runtime_load(pack,checkpoint,cpu)
        cpu_state = {key:value[:1].cpu() for key,value in state.items()}
        control = forecast(a,m,cpu_state,archive["cal"],kind,dynamic)[0]
        difference = (control-h[:1].cpu()).abs()
        atol = float(difference.max())
        torch.testing.assert_close(control,h[:1].cpu(),rtol=5e-5,atol=1e-10)
        parity = dict(max_abs=atol, nmse=float(errors(control,h[:1].cpu())[0]),
                      channel_shape=list(control.shape))
    dump(out,dict(fold=fold,checkpoint_sha256=sha(checkpoint),greedy=groups,
                  spectrum=resolution,CPU_CUDA=parity, true_labels_only_for_scoring=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fold",default="validation")
    p.add_argument("--compare-cpu",action="store_true")
    a=p.parse_args()
    replay(a.pack,a.checkpoint,a.out,a.fold,a.compare_cpu)
