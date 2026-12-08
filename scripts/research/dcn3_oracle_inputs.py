"""Prepare independent local certificates for the frozen V2 diagnostic groups."""

import argparse
from pathlib import Path

import numpy as np

from dcn2_reference import archive
from dcn3_capture import OLD,OUT,read
from dcn3_cert import Certifier
from dcn3_raw import native_first_actor


def inputs(out):
    cert=Certifier()
    records=read(OLD/"dataset/manifest.json")
    for name in ("pair-10","pair-12","pair-11","pair-13"):
        idx=next(r for r in records["groups"] if r["group"]==name)
        group,originals=archive(OLD,name)
        file=OLD/"dataset"/records["variants"]["10"][group["site"]]["atlas"]
        with np.load(OLD/"dataset"/idx["file"]) as frame, np.load(file) as atlas:
            data=cert.packet(frame,atlas)
            offsets=frame["offsets"]
        data["first"]=np.stack([native_first_actor(s,offsets) for s in originals.values()])
        np.savez_compressed(Path(out)/f"oracle-local-{name}.npz",**data)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    inputs(parser.parse_args().out)
