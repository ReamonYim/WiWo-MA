"""Time real V3 Full64 environment steps and 40-tick branches."""

from argparse import ArgumentParser
import fcntl
from pathlib import Path

import ssnaes_v2_bench as base
from ssnaes_v3_common import OUT
from ssnaes_v3_runtime import ResidentV3


def run(out,operation):
    base.ResidentV2=ResidentV3
    available=out/"bench-locks"
    available.mkdir(exist_ok=True)
    with (available/f"{operation}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if operation.startswith("stress"):
            base.pressure(out,int(operation.removeprefix("stress-")))
        else:
            base.run(out,operation)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("continuous","branch","stress-1000","stress-10000","stress-100000"))
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    run(a.out,a.operation)
