"""Replay frozen controller snapshots for causal branches and reconvergent histories."""

import argparse
from pathlib import Path

import numpy as np

from dcn2_mechanics import packet_rows
from dcn4_city import digest, read, write_json
from ssnaes_domain import OUT, STEP, targets, world_for
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.storage import decode


def generate(out):
    root = out/"paths"
    root.mkdir(exist_ok=True)
    for key in ("episode-15","episode-16"):
        archive=out/"plans"/f"{key}.json"
        plan=read(archive)
        _,cfg,world=world_for(plan["spec"])
        frame=plan["frames"][0]
        snapshot=decode(frame["controller"])
        b=frame["tick"]
        sequences=[]
        if key=="episode-15":
            for branch in plan["branches"]:
                world.restore(snapshot)
                samples=[world.state()]
                for i in range(1,41):
                    samples.append(world.apply(branch["command"] if i==1 else [],(b+i)*STEP))
                expected=packet_rows([branch["physical"]])[0]
                np.testing.assert_array_equal(packet_rows([samples[-1]])[0],expected)
                sequences.append(packet_rows(samples))
            target=root/"branches.npz"
        else:
            # Same-clock closed branch: a frozen car and frozen UE field.
            # Both histories finish at the actual initial mechanical target.
            bs=cfg["base_stations"][0]
            g=targets(cfg,plan["spec"],(b//10-9)*10)
            assert len(g)==1
            panel=next(p for p in bs["panels"] if p["id"]==g[0]["panel_id"])
            outward=constrained_target(cfg,bs["id"],panel["id"],[.008,0,0],[0.,0.,0.])
            outward["orientation_deg"]=g[0]["orientation_deg"]
            start_one=b+((10-b%10)%10)
            start_two=start_one+60
            for excursion in (False,True):
                world.restore(snapshot)
                samples=[world.state()]
                for j in range(1,181):
                    tick=b+j-1
                    cmd=[outward] if excursion and tick==start_one else g if excursion and tick==start_two else []
                    samples.append(world.apply(cmd,(tick+1)*STEP))
                sequences.append(packet_rows(samples))
            assert not np.array_equal(sequences[0][70],sequences[1][70])
            np.testing.assert_array_equal(sequences[0][-1],sequences[1][-1])
            target=root/"reconvergent.npz"
        np.savez_compressed(target,packets=np.asarray(sequences))
        write_json(target.with_suffix(".json"),dict(episode=key,input_plan_sha256=digest(archive),
                    sha256=digest(target),n_frames=sequences[0].shape[0],
                    provenance="Full original controller replay, no new intermediate RF labels."))
        print(target.name, np.asarray(sequences).shape,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    generate(p.parse_args().out)
