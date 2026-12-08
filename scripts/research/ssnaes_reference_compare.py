"""Score frozen operators against raw and cross-action certified fields separately."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dcn4_city import digest, read, write_json
from dcn_fit import rate
from ssnaes_evaluate import ranks
from ssnaes_model import run_field, sq
from ssnaes_physics import InitialCIR, OUT, SceneBase
from ssnaes_train import episode, load


def losses(h, y):
    h = h.to(y.dtype)
    dims = (1, 2, 3)
    h_delta, y_delta = h[1:] - h[:1], y[1:] - y[:1]
    numerator = sq(h_delta - y_delta).sum(dims)
    denominator = sq(y_delta).sum(dims)
    return dict(
        field_NMSE=(sq(h-y).sum(dims) / sq(y).sum(dims).clamp_min(1e-24)).tolist(),
        delta_NMSE=(numerator / denominator.clamp_min(1e-24)).tolist(),
        delta_error_energy=numerator.tolist(), delta_reference_energy=denominator.tolist(),
        same_state_deployed_rate=rate(y,h).sum(-1).tolist(),
    )


@torch.inference_mode()
def run(out):
    destination = out / "certified-model-comparison.json"
    if destination.exists():
        raise FileExistsError(destination)
    device = torch.device("cuda:0")
    a, r, e, h, ck = load(out, 12, device)
    methods = {"v4": r, "cir": r, "absolute": r, "recurrent": r, "experts": e, "hybrid": h}
    label = read(out / "dataset/episode-15.json")
    args, truth = episode(out, label, device)
    args = (*[v[:label["steps"]] for v in args[:-1]], args[-1])
    basis = SceneBase(out, device)
    with np.load(out / "dataset" / label["anchor"], allow_pickle=False) as archive:
        anchor = InitialCIR(archive, basis.frequency, device)
    with np.load(out / "paths/branches.npz", allow_pickle=False) as archive:
        paths = torch.as_tensor(archive["packets"], device=device)
    modes = {}
    for identity, sequence in read(out / "cross-action-reference.json")["groups"].items():
        source = out / f"certified-{identity}.npz"
        with np.load(source, allow_pickle=False) as archive:
            raw, certified = [torch.as_tensor(archive[k],device=device) for k in ("raw", "physical_finite")]
        branched = identity.startswith("counterfactual")
        refs = {"raw_fixed_budget": raw, "certified_partial_field": certified}
        weights = {k: rate(y,y).sum(-1).tolist() for k,y in refs.items()}
        metrics = {}
        for name, net in methods.items():
            method = "recurrent" if name == "experts" else name
            if branched:
                estimate = torch.stack([
                    run_field(net,a,packet,*basis.geometry(packet,anchor),args[-1],ck["nominal"],
                              method=method,initial=anchor.H0)[-1] for packet in paths
                ])
            else:
                estimate = run_field(net,a,*args,ck["nominal"],method=method,initial=truth[0])[[32,40,48,56]]
            metrics[name] = {k: losses(estimate,y) for k,y in refs.items()}
            if branched:
                utility = rate(estimate,estimate).sum(-1).tolist()
                choice = int(np.argmax(utility))
                for k,native in weights.items():
                    sp, kendall = ranks(utility,native)
                    metrics[name][k].update(spearman=sp,kendall=kendall,
                                             action_regret=max(native)-native[choice])
        modes[identity] = dict(labels=[f["name"] for f in sequence["frames"]],source_sha256=digest(source),
                               reference_MRT=weights, raw_vs_certified_rank=ranks(*weights.values()) if branched else None,
                               methods=metrics)
    write_json(destination,dict(groups=modes,weights_sha256=read(out / "fit/episodes-12/fit.json")["weights_sha256"],
                                extra_reference_scope="Independent shared support, partial certified field. No model uses it as input."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
