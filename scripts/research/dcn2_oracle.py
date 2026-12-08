"""Disentangle V1's privileged path Oracle from a strictly frozen tensor span."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dcn_fit import dump, errors, forecast, retrieve, runtime_load, sha, summarize, take

ROOT = Path(__file__).resolve().parents[2]


def spectral_oracle(kernel, y, center, threshold=1e-3):
    """Fit final complex field in the same columns, using a truncated SVD.

    Kernel order is (..., mode, frequency). Numerical rank uses normalized
    columns, while the solution is in original coefficient units.
    """
    matrix = kernel.transpose(-2, -1)
    norms = matrix.norm(dim=-2)
    active = norms > 1e-15
    scale = torch.where(active,norms,1.)
    unit = matrix/scale[...,None,:]
    gram = unit.mH @ unit
    # At most nine modes. CPU LAPACK on small Hermitian matrices avoids the
    # serial solver used by the CUDA complex128 batched SVD.
    eigvals, eigen = np.linalg.eigh(gram.cpu().numpy())
    s = torch.as_tensor(np.ascontiguousarray(eigvals[..., ::-1]), device=kernel.device).clamp_min(0.).sqrt()
    vectors = torch.as_tensor(np.ascontiguousarray(eigen[..., ::-1]), device=kernel.device)
    keep = (s>s[..., :1]*threshold) & (s>1e-15)
    ref = (matrix @ center[...,None])[...,0]
    residual = y-ref
    safe = torch.where(keep,s,1.)
    u = (unit @ vectors) * (keep/safe)[...,None,:]
    weights = (u.mH @ residual[...,None])[...,0]
    fitted = ref + (u @ weights[...,None])[...,0]
    update = (vectors @ (weights/safe)[...,None])[...,0]/scale
    return fitted,update,s,active,keep


def coercion(pred,target):
    p = (pred-target).abs().square()
    e = target.abs().square()
    d = pred.reshape(-1,4,40,64,64); y = target.reshape_as(d)
    dc = d[:,1:]-d[:,:1]; dy = y[:,1:]-y[:,:1]
    return dict(csi_global=float(p.sum()/e.sum()),csi=summarize(errors(pred,target)),
                delta=summarize((dc-dy).abs().square().sum((2,3,4))/dy.abs().square().sum((2,3,4))),
                delta_abs=summarize((dc-dy).abs().square().sum((2,3,4))))


@torch.inference_mode()
def run(root, dest):
    v1=root
    dev=torch.device("cuda:0")
    pack=v1/"static-pack-8"
    ck=v1/"static-physical"/"checkpoint.pt"
    atlas,model,state,obs,rows,_,stored=retrieve(pack,ck,dev,("validation","region"))
    _,_,closed=runtime_load(pack,v1/"static-modal"/"checkpoint.pt",dev)
    predictions=[]
    for start in range(0,len(rows),4):
        subset=take(state,slice(start,start+4))
        h=obs["H"][start:start+4].to(torch.complex128)
        pred,_=forecast(atlas,model,subset,stored["cal"],"physical",False)
        pure,_=forecast(atlas,None,subset,closed["cal"],"modal",False)
        k,_,_,_=atlas.kernel(subset)
        c=closed["cal"]["center"].to(torch.complex128)
        fit,update,s,active,keep=spectral_oracle(k,h,c,1e-3)
        loose,_,_,_,_=spectral_oracle(k,h,c,1e-6)
        n=active.sum(-1)
        valid=n>1
        smallest=torch.gather(s,-1,(n-1).clamp_min(0)[...,None])[...,0]
        nearest=s[...,0]/smallest.clamp_min(1e-18)
        coherent=torch.abs(k[...,0,:].conj()[:, :, :, None] @ k.permute(0,1,2,4,3))[...,0,:]
        norm=k.norm(dim=-1)
        corr=coherent/(norm[...,0,None]*norm).clamp_min(1e-30)
        correction=(pred-fit)
        span=fit-h
        cross=2*(correction.conj()*span).real.sum()
        full_error=(pred-h).abs().square().sum()
        zero_kernel=n==0
        predictions.append(dict(fold=rows[start]["split"], group=rows[start]["group"],
            physical=coercion(pred,h), closed=coercion(pure,h),
            frozen_span_truth_cfr_oracle=coercion(fit,h),
            frozen_span_looser_svd_oracle=coercion(loose,h),
            conditioned_links=int(valid.sum()), median_column_condition=float(nearest[valid].median()),
            condition=summarize(nearest[valid]), relative_rank_deficiency=float((keep.sum(-1)[valid]<n[valid]).float().mean()),
            rank_fraction_median=float((keep.sum(-1)[valid]/n[valid]).median()),
            LOS_other_correlations=summarize(corr[...,1:][(active[...,0,None]&active)[...,1:]]),
            zero_span_target_energy_fraction=float((h*zero_kernel[...,None]).abs().square().sum()/h.abs().square().sum()),
            relative_coefficient_update=summarize(update[active].abs()),
            error_partition=dict(projected_fit_error=float(span.abs().square().sum()/h.abs().square().sum()),
                                 excess_to_oracle=float(correction.abs().square().sum()/h.abs().square().sum()),
                                 signed_cross=float(cross/h.abs().square().sum()),total=float(full_error/h.abs().square().sum()))))
    dump(dest,dict(V1_checkpoint=sha(ck),scope="Final target CFR only for fitted-span oracle; no target paths, geometry, or basis additions.",
                   SVD_relative_cutoffs=[1e-3,1e-6],groups=predictions,
                   V1_original_oracle="Same ordered plane dictionary; target RT path identities, coefficients and delays; then alternative analytic phase; no Jones/gate enforcement."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v1",type=Path,default=ROOT/"artifacts/neural_wireless_environment_v1")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.v1,a.out)
