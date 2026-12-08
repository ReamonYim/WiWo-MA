"""Verify coherent sums against saved FP32 field slices and FP64 energy cross terms."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from dcn4_city import digest, read, write_json
from ssnaes_v3_common import OUT


def verify(out):
    checks={}
    for path in sorted((out/"closure").glob("*.json")):
        details=read(path)
        if not details["delta"]:
            continue
        binary=path.with_suffix(".npz")
        assert digest(binary)==details["arrays_sha256"]
        with np.load(binary,allow_pickle=False) as values:
            full=values["fields"].astype(np.complex128).sum(1)
            represented=values["delta_components"].astype(np.complex128).sum(1)
        maximum=float(abs(np.diff(full,axis=0)-represented).max())
        assert maximum<=2.e-9,(path,maximum)
        for v in details["delta"]:
            assert v["dt_s"]==.01
            total=np.sum(v["diagonal"])+np.sum(v["cross_matrix"])
            np.testing.assert_allclose(total,v["total"],rtol=1.e-12,atol=1.e-16)
        checks[path.stem]=dict(max_absolute_coherent_CSI_error=maximum,transitions=len(details["delta"]))
    write_json(out/"closure-parity.json",dict(threshold=2.e-9,checked=checks,
        scope="Serialized complex64 parts after double-precision per-state and per-delta composition; separate equality for FP64 coherent cross-energy totals."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    verify(p.parse_args().out)
