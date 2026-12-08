"""Recompute the frozen CST failure and isolate coherent field and scheduling effects."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from pnwo_cst_fit import digest, load_model, open_fold, operator_inputs, read, save
from pnwo_cst_model import direct_channel
from pnwo_dynamic_train import describe, ratio, reference_rates

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/neural_sim_v3/production-01"
CST = BASE / "continuous-operator-v1"
STUDY = BASE / "physics-anchored-operator-v2"
LABELS = (
    "native_LOS",
    "native_static",
    "native_actor",
    "native_mixed",
    "analytic_LOS",
    "learned_residual",
    "true_residual",
)
NOISE = 1e-8


def rates_and_coupling(truth, pred):
    # Full64 input has [UE, TX port, tone]; yield [tone, victim UE, stream UE].
    h = np.moveaxis(truth.astype(np.complex128), -1, 0)
    p = np.moveaxis(pred.astype(np.complex128), -1, 0)
    w = p.conj() / np.linalg.norm(p, axis=-1, keepdims=True).clip(1e-15)
    m = np.abs(np.einsum("fut,fkt->fuk", h, w)) ** 2 / h.shape[1]
    want = np.diagonal(m, axis1=1, axis2=2)
    inte = np.maximum(m.sum(axis=-1) - want, 0)
    return float(np.log2(1 + want / (inte + NOISE)).mean(axis=0).sum()), m, want, inte


def coherent(components, truth):
    scale = max(np.vdot(truth, truth).real, 1e-30)
    p = {name: float(np.vdot(x, x).real / scale) for name, x in components.items()}
    cross = {
        f"{a}+{b}": float(2 * np.vdot(v, w).real / scale)
        for (a, v), (b, w) in combinations(components.items(), 2)
    }
    return dict(power=p, cross_terms=cross)


def run(a):
    torch.set_num_threads(1)
    frozen = a.cst / "cpu-v1/frozen.json"
    model = load_model(a.cst / "cpu-v1", read(frozen), "cst", torch.device("cpu"))
    fold, receipt = open_fold(a.cst / "pack", "test", torch.device("cpu"), frozen)
    legacy = read(a.cst / "cpu-v1/test.json")
    manifest = read(a.out / "pack/test/manifest.json")
    if receipt["native_sha256"] != manifest["native_sha256"] or legacy[
        "frozen_sha256"
    ] != digest(frozen):
        raise ValueError("Different legacy route or checkpoint")
    observations = []
    errors = defaultdict(list)
    replay = []
    for d in fold:
        file = a.out / "pack/test" / f"{d['id']}.npz"
        if digest(file) != manifest["paths"][d["id"]]:
            raise ValueError("Changed diagnostic payload")
        with np.load(file, allow_pickle=False) as s:
            waves = s["components"]
        q, _ = model(operator_inputs(d, model.spec), d["offsets"])
        p0 = direct_channel(d, d["offsets"]).numpy()
        net = q.numpy()
        target = d["H"].numpy()
        predicted = [reference_rates(x) for x in net]
        selected = int(np.argmax(predicted))
        scores = legacy["models"]["cst"]["raw"]
        expected = next(x for x in scores if x["id"] == d["id"])
        for arm, (y, l, x, b) in enumerate(zip(target, p0, net, waves, strict=True)):
            known_los, static, vehicle, mixed = b.astype(np.complex128)
            res = x.astype(np.complex128) - l
            want = y.astype(np.complex128) - l
            exact = y.astype(np.complex128)
            tx_on = np.linalg.norm(l, axis=1) > 1e-15
            inactive = ~tx_on
            ws = np.linalg.norm(x, axis=1) > 1e-15
            gates = tx_on[:, None, :]
            # Carry the same number of allocated streams in all counterfactuals.
            hset = dict(
                analytic_LOS=l,
                learned=x,
                learned_muting_new_streams=x * gates,
                synthetic_ghosts_only=l + res * ~gates,
                on_LOS_streams_only=l + res * gates,
                oracle_original_LOS=known_los,
                oracle_native_static=l + static,
                oracle_native_actor=l + vehicle + mixed,
                oracle_native_reflections=l + static + vehicle + mixed,
                oracle_all_residual=l + want,
                wrong_conjugation_control=x.conj(),
            )
            rates, decomposition = {}, {}
            for name, p in hset.items():
                rate, X, power_i, inte = rates_and_coupling(y, p)
                if name == "learned":
                    errors["legacy_mrt_abs"].append(abs(rate - reference_rates(y, x)))
                observed = tx_on.T
                phantom = inactive.T
                ghost = X * phantom[:, None, :]
                indices = np.arange(40)
                ghost[:, indices, indices] = 0
                observed_interf = inte[observed].sum()
                rates[name] = rate
                decomposition[name] = dict(
                    desired=float(power_i[observed].mean()) if observed.any() else 0.0,
                    interference=float(observed_interf / max(observed.sum(), 1)),
                    interference_fraction_from_no_direct_streams=float(
                        ghost.sum(axis=-1)[observed].sum() / max(observed_interf, 1e-30)
                    ),
                )
            powers = coherent(
                dict(
                    zip(
                        LABELS,
                        (known_los, static, vehicle, mixed, l, res, want),
                        strict=True,
                    )
                ),
                exact,
            )
            l_energy = max(np.vdot(l, l).real, 1e-30)
            errLOS = ratio(l, known_los)
            errors["analytic_vs_native_LOS_nmse"].append(errLOS)
            errors["residual_to_analytic_power"].append(
                float(np.vdot(res, res).real / l_energy)
            )
            errors["residual_correlation"].append(
                float(
                    np.vdot(res, want).real
                    / np.sqrt(
                        max(np.vdot(res, res).real * np.vdot(want, want).real, 1e-60)
                    )
                )
            )
            errors["cst_csi_nmse"].append(ratio(x, y))
            errors["true_reflections_CSI_after_keep_analytic"].append(
                ratio(hset["oracle_native_reflections"], y)
            )
            errors["native_CIR_closure_nmse"].append(
                ratio(known_los + static + vehicle + mixed, y)
            )
            errors["candidate_free_actor_spurious_active_user_tones"].append(
                int((ws & inactive).sum())
            )
            errors["analytic_active_user_tones"].append(int(tx_on.sum()))
            errors["direct_link_rate"].append(rates["analytic_LOS"])
            errors["native_LOS_link_rate"].append(rates["oracle_original_LOS"])
            errors["learned_link_rate"].append(rates["learned"])
            if selected == arm:
                replay.append(
                    dict(
                        id=d["id"],
                        indices_match=selected == expected["action"],
                        frozen_predicted_beam_rate=expected["deployed_mrt_rate"],
                        rates=rates,
                    )
                )
            observations.append(
                dict(
                    id=d["id"],
                    arm=arm,
                    selected_by_CST=arm == selected,
                    rates=rates,
                    errors=dict(analytic_LOS=errLOS, learned=ratio(x, y)),
                    coherent=powers,
                    beam=decomposition,
                )
            )
        print(d["id"], selected, flush=True)
    if (
        not all(row["indices_match"] for row in replay)
        or max(
            abs(x["rates"]["learned"] - x["frozen_predicted_beam_rate"]) for x in replay
        )
        > 1e-4
    ):
        raise ValueError(
            "Independent MRT calculation does not reproduce frozen deployment"
        )
    selected_rate = {
        name: describe([row["rates"][name] for row in replay])
        for name in replay[0]["rates"]
    }
    all_rates = {
        name: describe([row["rates"][name] for row in observations])
        for name in observations[0]["rates"]
    }
    component_power = {
        name: describe([q["coherent"]["power"][name] for q in observations])
        for name in LABELS
    }
    cross = {
        k: describe([q["coherent"]["cross_terms"][k] for q in observations])
        for k in observations[0]["coherent"]["cross_terms"]
    }
    save(
        a.out / "beam-diagnosis.json",
        dict(
            scope="Previously viewed legacy test only",
            old_freeze_sha256=digest(frozen),
            numerical_checks={k: describe(v) for k, v in errors.items()},
            selected_action_rates_same_CST_selection=selected_rate,
            all_arm_rates=all_rates,
            beam_rate_oracle=all_rates["oracle_all_residual"],
            normalized_power=component_power,
            normalized_cross_terms=cross,
            beam_ghost_interference_fraction=describe(
                [
                    r["beam"]["learned"]["interference_fraction_from_no_direct_streams"]
                    for r in observations
                ]
            ),
            observations=observations,
            replay=replay,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cst", type=Path, default=CST)
    p.add_argument("--out", type=Path, default=STUDY)
    a = p.parse_args()
    if (a.out / "beam-diagnosis.json").exists():
        raise FileExistsError("Use a fresh diagnosis receipt")
    with torch.inference_mode():
        run(a)


if __name__ == "__main__":
    main()
