"""Measure fresh legal actions from mechanics through a resident wave worker."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json, digest, event
from nwt_accelerated import read
from nwt_production import RUN_ROOT
from nwt_tensor import receive, send
from pnwo_geometry import Scene, legal_branches, legal_context, read_groups


def identity(data):
    sha = hashlib.sha256()
    for key in (
        "p",
        "frame",
        "area",
        "material",
        "edge",
        "rmask",
        "rx",
        "rx_rot",
        "frequency",
        "actor_nodes",
    ):
        sha.update(np.ascontiguousarray(data[key]).tobytes())
    return np.array(sha.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUN_ROOT)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--tensor-python",
        default=os.environ.get(
            "WIWO_TORCH_PYTHON", "/root/anaconda3/envs/pointnet_gpu/bin/python"
        ),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--allocator-mib", type=int)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse completed legal-action batches"
    )
    args = parser.parse_args()
    if args.out.exists() or min(args.chunk, args.threads) < 1:
        parser.error("Use a new result path and positive chunk and threads")
    manifest = read(args.geometry / "manifest.json")
    progress = args.out.with_suffix(".progress.json")
    protocol = dict(
        geometry=digest(args.geometry / "manifest.json"),
        checkpoint=digest(args.fit / "checkpoint.pt"),
        device=args.device,
        threads=args.threads,
        chunk=args.chunk,
        allocator_mib=args.allocator_mib,
        visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    receipt = {"protocol": protocol, "batches": {}}
    if progress.exists():
        if not args.resume:
            parser.error(
                "A partial timing run exists. Use --resume or select a new path"
            )
        receipt = read(progress)
        if receipt["protocol"] != protocol:
            parser.error("Partial timing provenance differs")
    scale = manifest["scale"]
    train, train_sha = read_groups(args.root, scale, "train", with_channels=False)
    val, val_sha = read_groups(args.root, scale, "validation", with_channels=False)
    if manifest["splits"] != {"train": train_sha, "validation": val_sha}:
        raise ValueError("Geometry manifest uses different input data")
    group, selected = next(iter(val.items()))
    cfg = selected[0]
    scene = Scene(
        cfg,
        [x[2][0] for x in train.values()],
        len(manifest["static_triangle_ids"]),
        manifest["actor_patches"],
    )
    if scene.static_ids != manifest["static_triangle_ids"]:
        raise ValueError("Scene no longer matches fitted support")
    world, tick = legal_context(scale, group, cfg)
    worker = Path(__file__).with_name("pnwo_wave.py")
    options = [
        args.tensor_python,
        str(worker),
        "serve",
        "--fit",
        str(args.fit),
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--chunk",
        str(args.chunk),
    ]
    if args.allocator_mib is not None:
        options += ["--allocator-mib", str(args.allocator_mib)]
    launch = perf_counter()
    with subprocess.Popen(options, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:

        def query(d):
            t = perf_counter()
            send(p.stdin, d)
            size = sum(v.nbytes for v in d.values())
            result = receive(p.stdout)
            if result is None:
                raise RuntimeError("Wave worker ended before reply")
            return result, size, perf_counter() - t

        d, _ = scene.group(selected[2][:1])
        initial_response, _, _ = query(
            dict(d, environment=identity(d), carrier=np.array(manifest["carrier"]))
        )
        gpu = initial_response["GPU"].item() or None
        warmup = perf_counter() - launch
        if receipt.get("GPU", gpu) != gpu:
            raise ValueError("Partial timing GPU changed")
        receipt["GPU"] = gpu
        rows = receipt["batches"]
        initial = world.snapshot()
        for count in (1, 8, 32, 128):
            if str(count) in rows:
                continue
            started = perf_counter()
            world.restore(initial)
            states, seconds, shared = legal_branches(world, cfg, tick, count, 128)
            d, geometry = scene.group(states)
            token = identity(d)
            pieces = []
            profile = []
            for lo in range(0, count, args.chunk):
                hi = min(lo + args.chunk, count)
                x = {
                    k: v[lo:hi] if k in ("tx", "tx_rot", "tmask", "los") else v
                    for k, v in d.items()
                }
                response, input_bytes, ipc = query(
                    dict(x, environment=token, carrier=np.array(manifest["carrier"]))
                )
                pieces.append(response.pop("H"))
                profile.append(
                    dict(
                        ipc_wall_s=ipc,
                        input_bytes=input_bytes,
                        **{k: v.item() for k, v in response.items()},
                    )
                )
            h = np.concatenate(pieces)
            if (
                h.shape != (count, len(d["rx"]), d["tx"].shape[1], len(d["frequency"]))
                or not np.isfinite(h).all()
            ):
                raise ValueError("Invalid online channel")
            total = perf_counter() - started
            totals = {
                k: sum(row[k] for row in profile)
                for k in (
                    "ipc_wall_s",
                    "input_bytes",
                    "input_s",
                    "environment_s",
                    "render_s",
                    "output_s",
                )
            }
            item = dict(
                count=count,
                total_s=total,
                actions_per_s=count / total,
                shared_history_s=shared,
                mechanics_s=sum(seconds),
                geometry_s=geometry,
                output_bytes=h.nbytes,
                worker_peak_allocated_bytes=max(x["peak_bytes"] for x in profile),
                worker_peak_reserved_bytes=max(x["reserved_bytes"] for x in profile),
                worker_calls=len(profile),
                **totals,
            )
            rows[str(count)] = item
            atomic_json(progress, receipt)
            event("pnwo_live", **item)
        send(p.stdin, {"quit": np.array(True)})
        if p.wait() != 0:
            raise RuntimeError("Worker did not shut down cleanly")
    atomic_json(
        args.out,
        dict(
            device=args.device,
            GPU=gpu,
            static_build_s=scene.build_s,
            worker_warmup_s=warmup,
            group=group,
            precision="float64 and complex128",
            batches=rows,
            native_fallback_rate=None,
            resume_protocol=protocol,
        ),
    )


if __name__ == "__main__":
    main()
