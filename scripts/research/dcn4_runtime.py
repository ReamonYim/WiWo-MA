"""V4 GPU-resident complex Full64 CSI, device observations and MRT reward."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from dcn2_device import HEADER, PYTHON, STATS, WIDTH
from dcn3_runtime import Resident
from dcn4_city import OUT, digest, read


def serve(root, site, variant):
    import torch
    from dcn2_device import pose
    from dcn4_field import ActorGain, Field
    from dcn_cuda_graph import CapturedField
    from dcn_fit import rate

    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    saved = root/"fit/field.pt"
    assert digest(saved)==read(root/"fit/fit.json")["checkpoint"]
    state = torch.load(saved, weights_only=True, map_location=device)
    assert state["geometry_sha"]==digest(root/"actor-dictionary.json")
    head = None
    if variant in ("raw", "cert"):
        head = ActorGain().to(device)
        head.load_state_dict(state["models"][variant])
        head.eval()
    field = Field(root, site, device, False, budget=state["budget"], trained=head)
    field.scales = state["scales"][site]["3"]

    def calculate(src):
        return field(pose(src["tx"]), fused=True)[0]

    def score(src):
        full = calculate(src)
        reward = rate(full, full).sum(-1).to(torch.complex64)
        obs = full[:, :, :4, ::8].reshape(len(full), -1)
        return torch.cat((reward[:, None], obs), 1)

    inp, out = sys.stdin.buffer, sys.stdout.buffer
    out.write(b"ready")
    out.flush()
    cache = {}
    with torch.inference_mode():
        while header := inp.read(HEADER.size):
            n, full = HEADER.unpack(header)
            raw = np.frombuffer(inp.read(n*WIDTH*8), dtype=np.float64).reshape(n, WIDTH).copy()
            t0 = perf_counter()
            setup, feed, done = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            setup.record()
            packet = torch.from_numpy(raw).to(device)
            feed.record()
            answer = []
            # Keep memory bounded with four-environment tiles.
            for part in packet.split(4):
                key = (len(part), bool(full))
                if key not in cache:
                    cache[key] = CapturedField(calculate if full else score, dict(tx=part))
                answer.append(cache[key].run(dict(tx=part)))
            result = torch.cat(answer).to(torch.complex64)
            done.record()
            t1 = perf_counter()
            values = result.cpu().numpy()
            sync = perf_counter()-t1
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite certified Full64 field or reward")
            out.write(STATS.pack(setup.elapsed_time(feed)*.001, feed.elapsed_time(done)*.001,
                                 sync, perf_counter()-t0, torch.cuda.max_memory_allocated(),
                                 torch.cuda.max_memory_reserved()))
            out.write(memoryview(values).cast("B"))
            out.flush()


class ResidentV4(Resident):
    def __init__(self, out=OUT, site="v3-00", variant="geometry"):
        command = [PYTHON, str(Path(__file__).resolve()), "--out", str(out), "--site", site, "--variant", variant]
        start = perf_counter()
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        if self.proc.stdout.read(5)!=b"ready":
            raise RuntimeError(f"GPU V4 worker exit {self.proc.wait()}")
        self.init_s = perf_counter()-start


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--site", default="v3-00")
    parser.add_argument("--variant", choices=("geometry", "cert", "raw"), default="geometry")
    args = parser.parse_args()
    serve(args.out, args.site, args.variant)
