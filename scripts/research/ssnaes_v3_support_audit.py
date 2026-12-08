"""Measure independent mixed-order energy outside the online candidate bank."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from dcn4_city import digest, read, write_json
from ssnaes_v3_common import OUT


def audit(out):
    table=out/"mixed-bank.npz"
    assert digest(table)==read(table.with_suffix(".json"))["sha256"]
    with np.load(table,allow_pickle=False) as z:
        bank={k:{(int(l),*map(int,s)) for l,s in zip(z[f"{k}_link"],z[f"{k}_surface"],strict=True)}
              for k in (2,3) if f"{k}_link" in z.files}
    results={}
    for row in read(out/"plan.json")["trajectories"]:
        if row["split"]!="test":
            continue
        identity=row["id"]
        time=[{} for _ in range(row["frames"])]
        for i,step in enumerate(time):
            location=out/"higher"/identity/f"{i:03d}.npz"
            assert digest(location)==read(location.with_suffix(".json"))["sha256"]
            with np.load(location,allow_pickle=False) as z:
                for k in (2,3):
                    if f"{k}_link" not in z.files:
                        continue
                    links=z[f"{k}_link"]
                    g=z[f"{k}_gain"]
                    modes=[(int(l),*map(int,s)) for l,s in zip(links,z[f"{k}_surface_ids"],strict=True)]
                    observed=np.array([v in bank.get(k,()) for v in modes])
                    modes=len(modes)
                    total=float(np.sum(abs(g)**2))
                    covered=float(np.sum(abs(g[observed])**2))
                    step[str(k)]=dict(instances=modes,matches=int(observed.sum()),modal_energy=total,covered_energy=covered)
        source=read(out/"certified"/f"{identity}.json")
        raw=sum(x["raw_rows"] for x in source["frames"])
        matched=sum(x["matched_raw_rows"] for x in source["frames"])
        results[identity]=dict(independent_grid=time,native_rows=raw,native_rows_matched_per_record=matched,
          unresolved_native_records=raw-matched,raw_correspondence_fraction=matched/raw if raw else None,
          repeat_budget=source["budget_transitions"])
    write_json(out/"dynamic-support-audit.json",dict(scope="Mixed-order independent stationary fields compared with offline training candidate membership. Both sides use ordered exact triangle sequences. Coplanar alternatives may increase actual overlap.",mixed_bank_sha256=digest(table),results=results))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    audit(p.parse_args().out)
