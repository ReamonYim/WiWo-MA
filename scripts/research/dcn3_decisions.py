"""Audit ranking uncertainty without changing raw labels or frozen choices."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

from dcn3_capture import OUT, read
from dcn3_cert import Certifier
from wiwo_ma.neural_sim_v3.native import write_json


def tied_ranks(values, tolerance=1e-6):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    display = values.copy()
    first = 0
    for j in range(1, len(values) + 1):
        if j == len(values) or values[order[j]] - values[order[first]] > tolerance:
            display[order[first:j]] = values[order[first]]
            first = j
    return rankdata(display)


def ordering(left, right):
    x, y = tied_ranks(left), tied_ranks(right)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(spearman=None, kendall_tau_b=None)
    return dict(spearman=float(np.corrcoef(x, y)[0, 1]), kendall_tau_b=float(kendalltau(x, y).statistic))


def audit(root):
    out = root / "decision-audit.json"
    if out.exists():
        raise FileExistsError(out)
    groups = []
    for row in read(root / "reference-audit.json")["groups"]:
        arms = [x["arm"] for x in row["arms"]]
        refs = row["ref_scores"]
        raw = np.asarray(refs["H100"]["ideal"])
        best = int(raw.argmax())
        uncertainty = np.asarray(row["per_arm_budget_reward_disagreement"])
        groups.append(dict(group=row["group"],
            comparisons={key: ordering(raw, refs[key]["ideal"]) for key in ("H200", "finite")},
            best_at_H100=arms[best],
            uncertainty_competitors=[
                dict(arm=arms[i], H100_gap=float(raw[best]-raw[i]),
                     empirical_disagreement_bound=float(uncertainty[best]+uncertainty[i]))
                for i in range(len(raw)) if i != best
                and raw[best]-raw[i] <= uncertainty[best]+uncertainty[i]
            ]))
    decisions = read(root / "holdout" / "policy" / "result.json")["decisions"]
    write_json(out, dict(
        paired_references=groups,
        same_history_policy={k: ordering(v["native_rates"], v["rewards"]) for k, v in decisions.items()},
        tolerance_bit_per_second_hz=1e-6,
        ranking_scope="MRT ties use midranks; competitors use centered empirical budget disagreement, not confidence intervals.",
    ))


def witness(root):
    folder = root / "holdout" / "trajectory"
    output = folder / "witness-visibility.json"
    if output.exists():
        raise FileExistsError(output)
    mesh = Certifier()
    cases = []
    for stamp, receipt in read(folder / "result.json")["cases"].items():
        state = read(folder / stamp / "physical-state.json")
        actor, = state["actors"]
        center = np.asarray(actor["position_m"])
        rotation = np.asarray(actor["rotation_matrix"])
        tx = np.asarray(state["tx_port_positions"]).reshape(64, 3)[60]
        rx = np.asarray(state["rx_port_positions"]).reshape(40, 3)[0]
        start = ((tx - center) @ rotation)[None]
        end = ((rx - center) @ rotation)[None]
        local_los = not bool(mesh.hits(start, end, np.ones(1, dtype=bool))[0])
        cases.append(dict(timestamp=state["timestamp"], independent_actor_visibility=local_los,
                          native_los=receipt["native_probe_link_los"]))
    write_json(output, dict(user=0, tx_port=60, cases=cases,
                           agrees=sum(x["independent_actor_visibility"] == x["native_los"] for x in cases)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--witness", action="store_true")
    arguments = parser.parse_args()
    (witness if arguments.witness else audit)(arguments.out)
