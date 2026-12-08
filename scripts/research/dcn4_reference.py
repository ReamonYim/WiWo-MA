"""Independently certify 100K/200K cross-action unions without changing labels."""

import argparse
import fcntl
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import kendalltau, spearmanr

from dcn2_reference import _capture, archive
from dcn4_city import OUT, V3, read, write_json
from dcn_env import communication
from nwt_native_support import ACTOR_PREFIX, SpecularFaces
from nwt_reference_convergence import load_solve
from pnwo_dynamic_corpus import ASSETS
from pnwo_dynamic_dataset import DEFAULT_HIT
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import keyed_rows, reconstruct
from wiwo_ma.platform.config import frequency_offsets


GROUPS = ("cert-15", "space-14")


def original(out, group):
    return archive(V3 if group.startswith("cert-") else out, group)


def capture(out, group):
    spec, folders = original(out, group)
    root = out/"probe-200k"/group
    root.mkdir(parents=True, exist_ok=True)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        _capture(out, root, spec, folders)


def magnitude(x):
    return (abs(x)**2).sum((1, 2, 3))


def error(h, y):
    return magnitude(h-y)/magnitude(y).clip(1e-30)


def delta(x):
    return x[1:]-x[:1]


def evaluate(out):
    start = perf_counter()
    result = []
    cached_geometry = None
    for group in GROUPS:
        _, original_rows = original(out, group)
        new = out/"probe-200k"/group
        assert read(new/"run.json")["status"]=="completed"
        arms, narrow100, narrow200, raw = [], [], [], []
        union = set()
        for arm, origin in original_rows.items():
            cfg, a, ta = load_solve(origin, read(origin/"receipt.json"))
            _, b, tb = load_solve(new/arm, read(new/arm/"receipt.json"))
            x, y = keyed_rows(ta), keyed_rows(tb)
            union.update(x)
            union.update(y)
            f = frequency_offsets(cfg)

            def summarize_rows(z):
                count = [len(items) for (_, seq), items in z.items()
                         if len(seq)==1 and seq[0][0].startswith(ACTOR_PREFIX)]
                return dict(actor_first_records=sum(count), actor_first_record_keys=len(count), multiplicity_max=max(count, default=0))

            arms.append(arm)
            narrow100.append(a[:, 0])
            narrow200.append(b[:, 0])
            raw.append(dict(native100=summarize_rows(x), native200=summarize_rows(y),
                            state=read(origin/"physical-state.json")))
        if cached_geometry is None:
            cached_geometry = SpecularFaces(cfg, ASSETS), Mesh(cfg, FirstHit(DEFAULT_HIT), "full64")
        catalog, mesh = cached_geometry
        reference = []
        for case in raw:
            state = case.pop("state")
            solved = reconstruct(union, state, cfg, catalog, mesh, f)
            checked = np.zeros_like(narrow100[0], dtype=np.complex128)
            identity, actors = set(), set()
            for key, ray in solved.items():
                ue, _, tx = key[0]
                unique = (ue, tx, tuple(np.rint(ray["positions"][1:-1].ravel()*1e5).astype(int)),
                          tuple(np.rint(np.asarray(ray["materials"]).ravel()*1e5).astype(int)))
                if unique in identity:
                    continue
                identity.add(unique)
                checked[ue, tx] += ray["coeff"]*np.exp(-2j*np.pi*ray["length"]/299792458.*f)
                if any(seg[0].startswith(ACTOR_PREFIX) for seg in key[1]):
                    actors.add(unique)
            case.update(reconstructed_geometry=len(identity), actor_geometry=len(actors),
                        unresolved_primitive_chains=len(union)-len(solved))
            reference.append(checked)
        a, b, c = map(np.stack, (narrow100, narrow200, reference))
        raw_rates = {tag:communication(y) for tag, y in (("100K", a), ("200K", b), ("finite", c))}
        base = raw_rates["100K"]
        best = int(base.argmax())
        uncertainty = abs((raw_rates["200K"]-raw_rates["200K"][0])-(base-base[0]))
        result.append(dict(group=group, arms=arms, raw=raw, union=len(union), scores=raw_rates,
                           best={k:arms[int(v.argmax())] for k,v in raw_rates.items()},
                           comparison={k:dict(csi=error(y, a), delta=error(delta(y), delta(a)),
                               spearman=float(spearmanr(base, raw_rates[k]).statistic),
                               kendall=float(kendalltau(base, raw_rates[k]).statistic))
                               for k,y in (("200K", b), ("finite", c))},
                           native_gap_top2=float(np.sort(base)[-1]-np.sort(base)[-2]),
                           empirical_centered_disagreement=uncertainty,
                           uncertain_challengers=[arms[i] for i in range(4) if i!=best
                                                   and base[best]-base[i]<=uncertainty[best]+uncertainty[i]]))
        np.savez_compressed(out/f"reference-{group}.npz", H100=a, H200=b, finite=c, arms=arms)
        print(group, result[-1]["best"], flush=True)
    write_json(out/"reference-audit.json", dict(groups=result, wall_s=perf_counter()-start,
        scope="Observed chain union certified independently at four actions. Duplicate geometry is merged only in the independent reference."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("capture", "evaluate"))
    p.add_argument("--group", choices=GROUPS)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    if a.mode=="capture":
        capture(a.out, a.group)
    else:
        evaluate(a.out)
