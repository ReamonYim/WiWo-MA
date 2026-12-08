"""Score the unchanged field against both archived budgets at the same states."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dcn_fit import dump, forecast, metrics, rate, retrieve, sha


@torch.inference_mode()
def run(root):
    output = root / "field-budget-sensitivity.json"
    if output.exists():
        raise FileExistsError(output)
    device = torch.device("cuda:0")
    pack = root / "static-pack-8"
    weights = root / "static-physical" / "checkpoint.pt"
    atlas, model, state, obs, rows, _, stored = retrieve(pack, weights, device, ("validation",))
    h = forecast(atlas, model, state, stored["cal"], "physical", False)[0]
    reference = []
    for row in rows:
        path = root / "reference-static-200000" / row["arm"]
        with np.load(path / "channel.npz", allow_pickle=False) as captured:
            np.testing.assert_array_equal(atlas.offsets.cpu().numpy(), captured["frequency_offsets_hz"])
            reference.append(captured["H"][:, 0])
    old = obs["H"]
    alternative = torch.from_numpy(np.stack(reference)).to(device)
    original_score = rate(old, old).sum(-1)
    alternative_score = rate(alternative, alternative).sum(-1)
    original_order = original_score.argsort(descending=True)
    alternative_order = alternative_score.argsort(descending=True)
    spearman = 1. - float((original_order.argsort()-alternative_order.argsort()).square().sum())/10.
    dump(output, dict(
        frozen_checkpoint_sha256=sha(weights), scope="Fixed model scored after freeze, no 200K model selection.",
        reference_100k_rates=original_score.tolist(), reference_200k_rates=alternative_score.tolist(),
        budget_rank_spearman=spearman,
        reference_100k_best=rows[int(original_order[0])]["arm"],
        reference_200k_best=rows[int(alternative_order[0])]["arm"],
        changed_reference_choice_regret=float(alternative_score.max()-alternative_score[original_order[0]]),
        prediction_vs_200k=metrics(h, dict(obs, H=alternative),rows,stored["floor"]),
    ))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    run(a.out)
