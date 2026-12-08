"""Certify geometry and compare raw support under paired native ray budgets."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_group_store import sha_file
from nwt_native_support import SpecularFaces
from pnwo_anchor_kernels import ratio
from pnwo_cir_capture import read
from pnwo_dynamic_corpus import ASSETS, DynamicScenes
from pnwo_dynamic_dataset import DEFAULT_HIT
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import keyed_rows, reconstruct
from pnwo_support_oracle import STUDY
from pnwo_support_study import births
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import frequency_offsets


def load(path):
    run = read(path / "run.json")
    captures = {}
    for arm, p in run["frames"].items():
        state = read(path / f"{arm}-physical.json")
        target = path / arm / "channel.npz"
        assert sha_file(target) == p["CSI_sha256"]
        tables = []
        for name, proof in p["paths"].items():
            f = path / arm / name
            assert sha_file(f) == proof["sha256"]
            with np.load(f, allow_pickle=False) as packet:
                tables.append(dict(packet))
        with np.load(target, allow_pickle=False) as packet:
            captures[arm] = (
                state,
                packet["H"][:, 0].astype(complex),
                keyed_rows(tables),
            )
    return run, captures


def run(out, prefix):
    if out.exists():
        raise FileExistsError(out)
    scenes = DynamicScenes(ASSETS, "full64")
    rows = []
    mesh = catalog = None
    for first in (0, 2):
        a, b = [load(STUDY / f"{prefix}-{i}") for i in (first, first + 1)]
        assert a[0]["group"] == b[0]["group"] and a[0]["rays"] != b[0]["rays"]
        group = a[0]["group"]
        cfg = scenes.configuration(group)
        if mesh is None:
            mesh = Mesh(cfg, FirstHit(DEFAULT_HIT), "full64")
            catalog = SpecularFaces(cfg, ASSETS)
        f = frequency_offsets(cfg)
        start = perf_counter()
        reports = {}
        cert = {}
        for arm in ("control", "joint"):
            pa, ha, ka = a[1][arm]
            pb, hb, kb = b[1][arm]
            assert pa == pb
            solved = reconstruct(
                tuple(sorted(ka.keys() | kb.keys())), pa, cfg, catalog, mesh, f
            )
            both = ka.keys() & kb.keys()
            cert[arm] = set(solved)
            reports[arm] = dict(
                native_disagreement_nmse=ratio(ha, hb),
                keys=[len(ka), len(kb)],
                common_keys=len(both),
                shared_multiplicity_changes=sum(len(ka[k]) != len(kb[k]) for k in both),
                certified_keys=[len(set(ka) & cert[arm]), len(set(kb) & cert[arm])],
                certified_missing_per_budget=[
                    len(cert[arm] - k.keys()) for k in (ka, kb)
                ],
            )
        delta = [v[1]["joint"][1] - v[1]["control"][1] for v in (a, b)]
        born = [births(v[1]["control"][2], v[1]["joint"][2]) for v in (a, b)]
        unique = [{r[1] for r in x} for x in born]
        report = dict(
            group=group["id"],
            time_offset_ticks=group["counterfactual_tick_shift"],
            budgets=[a[0]["rays"], b[0]["rays"]],
            comparison_s=perf_counter() - start,
            birth=dict(
                raw_counts=[len(x) for x in born],
                independently_finite_keys=[len(k & cert["joint"]) for k in unique],
                repeated_keys=len(unique[0] & unique[1]),
                repeated_and_certified_keys=len(unique[0] & unique[1] & cert["joint"]),
            ),
            relative_delta_against_second_budget=ratio(*delta),
            delta_energy=[float(np.vdot(x, x).real) for x in delta],
            per_state=reports,
        )
        rows.append(report)
        print(report, flush=True)
    write_json(
        out,
        dict(
            pairs=rows,
            scope="Diagnostic only. Neither ray budget is presumed ground truth.",
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=STUDY / "boundary-certified.json")
    p.add_argument("--prefix", default="retry-boundary")
    a = p.parse_args()
    run(a.out, a.prefix)
