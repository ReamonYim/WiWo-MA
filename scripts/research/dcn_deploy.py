"""Export the minimum resident field from a frozen validation checkpoint."""

import argparse
from pathlib import Path

import torch

from dcn_fit import dump, forecast, load, runtime_load, sha


@torch.inference_mode()
def export(pack, checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    target = torch.device("cuda:0")
    atlas, model, before = runtime_load(pack,checkpoint,target)
    kind = before["protocol"]["kind"]
    keys = {
        "modal": {"center"},
        "idw": {"relative", "ratios"},
        "coordinate": {"reference", "csi_scale"},
        "multiscale": {"reference", "csi_scale"},
        "frozen_phase": {"center", "modal_scale", "reference", "reference_length"},
    }.get(kind, {"center", "modal_scale", "reference"})
    deploy = dict(before, cal={key:val for key,val in before["cal"].items() if key in keys})
    temporary = output.with_suffix(".tmp")
    torch.save(deploy, temporary)
    new_atlas, new_model, after = runtime_load(pack, temporary, target)
    _, state, _, _, _ = load(pack,target,("validation",))
    old = forecast(atlas,model,state,before["cal"],kind,before["dynamic"])[0]
    new = forecast(new_atlas,new_model,state,after["cal"],kind,before["dynamic"])[0]
    assert torch.equal(old,new)
    temporary.replace(output)
    dump(output.with_suffix(".json"),dict(parent_sha256=sha(checkpoint), deployment_sha256=sha(output),
                                          checkpoint_bytes=checkpoint.stat().st_size,
                                          deployment_bytes=output.stat().st_size,
                                          atlas_disk_bytes=(pack/"atlas.npz").stat().st_size,
                                          atlas_gpu_buffer_bytes=sum(q.numel()*q.element_size()
                                                                      for q in atlas.buffers()),
                                          full64=list(new.shape),exact_CUDA_equal=True,
                                          resident_keys=sorted(keys)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    export(a.pack,a.checkpoint,a.out)
