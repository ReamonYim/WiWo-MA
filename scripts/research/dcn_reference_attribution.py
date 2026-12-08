"""Compare the frozen 100K/200K pair and independently certify high-impact records."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn_capture import OUT, read
from dcn_data import static_index
from nwt_native_support import SpecularFaces
from nwt_reference_convergence import load_solve, path_rows
from pnwo_dynamic_corpus import ASSETS
from pnwo_dynamic_dataset import DEFAULT_HIT
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import keyed_rows, reconstruct
from pnwo_reference import attribution, attribution_metrics
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import frequency_offsets


class EmptyActorCatalog(SpecularFaces):
    def pose(self, state):
        assert state["actors"] == [None]
        return {}


def compare(out):
    target = out / "static-reference-attribution.json"
    if target.exists():
        raise FileExistsError(target)
    start = perf_counter()
    ref = out / "reference-static-200000"
    assert read(ref / "run.json")["status"] == "completed"
    results = []
    power = {}
    catalog = mesh = None
    for path, state, fold, group, arm in static_index(out):
        if fold != "validation":
            continue
        cfg, a, tables = load_solve(path, read(path / "receipt.json"))
        _, b, alt = load_solve(ref / arm, read(ref / arm / "receipt.json"))
        offsets = frequency_offsets(cfg)
        diag, parts = attribution((a, path_rows(tables)), (b, path_rows(alt)), offsets)
        rows, other = keyed_rows(tables), keyed_rows(alt)

        def coherent(x):
            if not x:
                return np.zeros(len(offsets), dtype=complex)
            return sum(value*np.exp(-2j*np.pi*delay*offsets) for _,delay,value,_,_ in x)

        keys = rows.keys() | other.keys()
        difference = {k:float(np.sum(abs(coherent(rows.get(k))-coherent(other.get(k)))**2))
                      for k in keys}
        prominent = sorted(keys, key=difference.get, reverse=True)[:12]
        if catalog is None:
            catalog = EmptyActorCatalog(cfg, ASSETS)
            mesh = Mesh(cfg, FirstHit(DEFAULT_HIT), "full64")
        fields = reconstruct(prominent, dict(state, actors=[None]), cfg, catalog, mesh, offsets)
        certificate = []
        for key in prominent:
            physics = fields.get(key)
            before = rows.get(key, [])
            after = other.get(key, [])
            best_delay_error = best_coeff_error = law = None
            if physics is not None:
                length = physics["length"]
                law = physics["law_max"]
                best_delay_error = min(abs(x[1]*299792458.-length) for x in before+after)
                best_coeff_error = min(abs(x[2]-physics["coeff"]) for x in before+after)
            certificate.append(dict(link=key[0], surfaces=key[1], rows_100k=len(before), rows_200k=len(after),
                                    row_group_diff_energy=difference[key], independently_valid=physics is not None,
                                    nearest_length_error_m=best_delay_error,
                                    single_coeff_abs_error=best_coeff_error, law_max=law))
        row = dict(group=group, arm=arm, CSI=diag, certified=certificate)
        power[arm] = a, b, parts
        if arm != "control":
            ra, rb, c = power["control"]
            row["delta"] = attribution_metrics({k:x-c[k] for k,x in parts.items()}, (b-rb)-(a-ra), a-ra)
        results.append(row)
    write_json(target,dict(cases=results,wall_s=perf_counter()-start,
                           scope="Diagnostic after freeze. No path was deleted, added to training or promoted to a merged ground truth."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    compare(a.out)
