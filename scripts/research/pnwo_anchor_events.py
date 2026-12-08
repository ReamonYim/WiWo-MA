"""Measure what an observed subset reveals about native Actor-link transitions."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from pnwo_anchor_data import STUDY, read
from pnwo_anchor_kernels import anchor_ports
from wiwo_ma.neural_sim_v3.native import write_json


def presence(data, idx=None):
    use = data["control_kind"] >= 2
    if idx is not None:
        use &= np.isin(data["control_tx"], idx)
    x = np.zeros((40, 16), dtype=bool)
    x[data["control_rx"][use], data["control_tx"][use] // 4] = True
    return x


def triplet(expected, estimate):
    return np.array(
        [
            (expected & estimate).sum(),
            (~expected & estimate).sum(),
            (expected & ~estimate).sum(),
        ]
    )


def stats(v):
    tp, fp, fn = map(int, v)
    return dict(tp=tp, fp=fp, fn=fn, f1=2 * tp / max(2 * tp + fp + fn, 1))


def run(a):
    manifest = read(a.pack / "manifest.json")
    receipts = sorted(manifest["paths"])
    previous = {}
    scores = defaultdict(lambda: defaultdict(lambda: np.zeros(3, dtype=int)))
    rows = []
    for name in receipts:
        with np.load(a.pack / (name + ".npz"), allow_pickle=False) as d:
            route = str(d["route"])
            t = float(d["timestamp"])
            expected = presence(d)
            sparse = {n: presence(d, anchor_ports(n)) for n in (1, 2, 3)}
        if route in previous:
            old_t, old, old_sparse = previous[route]
            if t <= old_t:
                raise ValueError("Require chronological contiguous controls")
            now = (expected & ~old, old & ~expected)
            row = dict(
                id=name,
                gap_s=t - old_t,
                native_birth=int(now[0].sum()),
                native_death=int(now[1].sum()),
                policies={},
            )
            for n in sparse:
                for method, predicted in (
                    (
                        f"consecutive_measured_CIR_{n}",
                        (sparse[n] & ~old_sparse[n], old_sparse[n] & ~sparse[n]),
                    ),
                    (
                        f"causal_previous_only_{n}",
                        (np.zeros_like(expected), np.zeros_like(expected)),
                    ),
                ):
                    row["policies"][method] = {}
                    for i, label in enumerate(("birth", "death")):
                        v = triplet(now[i], predicted[i])
                        scores[method][label] += v
                        row["policies"][method][label] = stats(v)
            rows.append(row)
        previous[route] = (t, expected, sparse)
    write_json(
        a.out,
        dict(
            scope="Raw engineering RT identities pooled to UE–panel Actor presence, Control only",
            paired_transitions=len(rows),
            scores={k: {m: stats(n) for m, n in v.items()} for k, v in scores.items()},
            caveat="Consecutive measurements include a paid current CIR. Past-only copy proposes zero temporal events. Neither is a learned event detector.",
            rows=rows,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, default=STUDY / "pack/validation")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    run(a)


if __name__ == "__main__":
    main()
