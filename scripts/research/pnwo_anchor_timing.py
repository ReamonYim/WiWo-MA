"""Live optional Torch CUDA worker for the staged legal-action benchmark."""

import argparse
import io
import json
import struct
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HEADER = struct.Struct("!QQ")


def transmit(wire, stats, arrays=None):
    meta = json.dumps(stats).encode()
    with io.BytesIO() as data:
        if arrays is not None:
            np.savez(data, **arrays)
        with data.getbuffer() as payload:
            wire.write(HEADER.pack(len(meta), len(payload)))
            wire.write(meta)
            wire.write(payload)
            wire.flush()


def receive(wire):
    header = wire.read(HEADER.size)
    if not header:
        return None, None
    m, n = HEADER.unpack(header)
    meta = json.loads(wire.read(m))
    data = wire.read(n)
    if len(data) != n:
        raise EOFError("Truncated CUDA benchmark packet")
    return meta, data


def serve(directory):
    import torch

    from pnwo_anchor_model import AnchoredOperator
    from pnwo_anchor_train import FEATURES, code_hashes, read, sha, synchronizer

    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable to benchmark worker")
    torch.set_num_threads(1)
    lock = read(directory / "frozen.json")
    file = directory / "physics.pt"
    if lock["code"] != code_hashes() or lock["models"]["physics"]["sha"] != sha(file):
        raise ValueError("CUDA model does not match frozen training")
    weights = torch.load(file, map_location=device, weights_only=True)
    net = AnchoredOperator(**weights["spec"]).to(device).eval()
    if net.budget != 2:
        raise ValueError("Live benchmark uses the 2-port Control budget")
    sync = synchronizer(device)
    warmed = set()
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    transmit(
        sink,
        dict(
            device=torch.cuda.get_device_name(device), device_version=torch.version.cuda
        ),
    )
    with torch.inference_mode():
        while True:
            meta, data = receive(source)
            if meta is None:
                break
            sync()
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            with np.load(io.BytesIO(data), allow_pickle=False) as p:
                packet = {k: torch.from_numpy(p[k]).to(device) for k in FEATURES}
                pilot = torch.from_numpy(p["pilot"]).to(device)
            sync()
            transferred = perf_counter()
            batch = len(packet["tx"])
            warmup_s = 0.0
            if batch not in warmed:
                warm_start = perf_counter()
                for _ in range(meta["warmup"]):
                    net(packet, pilot)
                sync()
                warmup_s = perf_counter() - warm_start
                warmed.add(batch)
            samples = []
            for _ in range(meta["repeats"]):
                sync()
                start_net = perf_counter()
                field = net(packet, pilot)[1:]
                sync()
                samples.append(perf_counter() - start_net)
            before_copy = perf_counter()
            value = field.cpu().numpy()
            sync()
            after_copy = perf_counter()
            transmit(
                sink,
                dict(
                    tensor_load_and_h2d_s=transferred - start,
                    warmup_s=warmup_s,
                    propagation_s=samples,
                    one_output_copy_s=after_copy - before_copy,
                    allocated=torch.cuda.max_memory_allocated(device),
                    reserved=torch.cuda.max_memory_reserved(device),
                ),
                {"H": value},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    serve(parser.parse_args().checkpoint)
