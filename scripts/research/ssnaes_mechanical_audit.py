"""Verify endpoint packet and restored-controller equivalence on frozen trajectories."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn2_capture import physical_hash
from dcn2_mechanics import packet_rows
from dcn4_city import digest, read, write_json
from ssnaes_domain import OUT, STEP, world_for
from wiwo_ma.platform.storage import decode


def audit(out):
    started = perf_counter()
    target = out / "mechanical-equivalence.json"
    if target.exists():
        raise FileExistsError(target)
    results = []
    for spec in read(out / "scenario-domain.json")["episodes"]:
        source = out / "plans" / f"{spec['id']}.json"
        assert digest(source) == spec["plan_sha256"]
        plan = read(source)
        _, _, world = world_for(plan["spec"])
        normal = plan["frames"]
        steps = {1,len(normal)//2,len(normal)-1}
        with_command = [j for j, p in enumerate(normal) if p["command"]]
        if with_command:
            steps.add(with_command[0])
        checks = [(normal[j-1],normal[j]) for j in sorted(steps)]
        checks.extend((normal[0], b) for b in plan["branches"])
        max_abs = 0.
        for start, end in checks:
            world.restore(decode(start["controller"]))
            compact = world.apply(end["command"], end["tick"]*STEP, packet=True)
            state = world.state()
            assert physical_hash(state) == end["state_sha256"], (spec["id"],end["step"])
            for key in ("positions", "rotations", "velocities", "angular_velocities"):
                np.testing.assert_array_equal(state[key],end["physical"][key])
            exact = packet_rows([end["physical"]])[0]
            np.testing.assert_array_equal(compact,exact)
            max_abs = max(max_abs,float(abs(compact-exact).max()))
        results.append(dict(episode=spec["id"],checks=len(checks),command_steps=sum(bool(b["command"]) for _,b in checks),
                            branches=len(plan["branches"]),all_state_hashes_identical=True,packet_max_abs=max_abs))
    write_json(target,dict(results=results,wall_s=perf_counter()-started,
                          scope="Exact same controller, legal commands and endpoints including the moving car and users."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    audit(p.parse_args().out)
