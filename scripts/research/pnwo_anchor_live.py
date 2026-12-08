"""Measure legal Full64 requests with archived shared Control CSI or CIR anchors."""

import argparse
import io
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_group_store import sha_file
from nwt_mechanics_fast import BranchWorld
from pnwo_anchor_data import STUDY, read
from pnwo_anchor_kernels import (
    allocate_measured,
    anchor_ports,
    arm_record,
    blend,
    carrier_factor,
    idw,
    optional_exact_anchors,
    path_transport,
    ranges,
)
from pnwo_anchor_mechanics import AnchorWorld
from pnwo_anchor_timing import receive, transmit
from pnwo_cst_data import SceneEncoder
from pnwo_dynamic_corpus import (
    ASSETS,
    DEFAULT_ROOT,
    LEAD_TICKS,
    DynamicScenes,
    schedule,
)
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.physics import constrained_target
from wiwo_ma.platform.storage import encode, plain


class EndpointVisibility:
    """Memoize exact rays per TX across a common, ordered set of RXs."""

    def __init__(self, calculate):
        self.calculate = calculate
        self.cache = {}
        self.identity = None
        self.counts = np.zeros(2, dtype=int)

    def blocked(self, start, end, *args):
        tx = start.reshape(-1, 64, 3)[0]
        rx = end.reshape(-1, 64, 3)[:, 0]
        actor = args[0] if args else None
        identity = rx.tobytes()
        if actor is not None:
            identity += np.asarray(actor["position_m"], float).tobytes()
            identity += np.asarray(actor["rotation_matrix"], float).tobytes()
        if identity != self.identity or len(self.cache) > 4096:
            self.cache.clear()
            self.identity = identity
        keys = [p.tobytes() for p in tx]
        missing = {k: p for k, p in zip(keys, tx, strict=True) if k not in self.cache}
        if missing:
            p = np.asarray(list(missing.values()))
            src = np.broadcast_to(p, (len(rx), len(p), 3)).reshape(-1, 3)
            dst = np.broadcast_to(rx[:, None], (len(rx), len(p), 3)).reshape(-1, 3)
            new = self.calculate(src, dst, *args).reshape(len(rx), len(p))
            self.cache.update(zip(missing, new.T, strict=True))
        self.counts += [len(keys) - len(missing), len(missing)]
        return np.column_stack([self.cache[k] for k in keys]).reshape(-1)


def execute(world, snapshot, commands, tick):
    world.restore(snapshot)
    world.submit_many(commands)
    result = world.advance_to(tick / 100)
    if not all(m["completed"] for m in result["mechanics"]):
        raise ValueError("Mechanical command did not settle")
    return result


def runtime(worker, encoded, anchor, pilot, offsets, repeats, tile):
    features = ("tx", "query", "delay_s", "carrier_factor", "direct")
    context = {k: encoded[k] for k in ("env", "scene")}
    details = []
    for start in range(0, len(encoded["tx"]), tile):
        packet = {
            k: np.concatenate((anchor[k][:1], encoded[k][start : start + tile]))
            for k in features
        }
        transact = perf_counter()
        transmit(
            worker.stdin,
            {"warmup": 3, "repeats": repeats},
            dict(packet, **context, pilot=pilot, offsets=offsets),
        )
        stats, value = receive(worker.stdout)
        if stats is None:
            raise RuntimeError("Live CUDA worker exited")
        with np.load(io.BytesIO(value), allow_pickle=False) as result:
            if (
                len(packet["tx"]) - 1 != len(result["H"])
                or not np.isfinite(result["H"]).all()
            ):
                raise ValueError("Malformed Full64 CUDA result")
        stats["pipe_decode_and_repeat_wall_s"] = perf_counter() - transact
        details.append(stats)
    return details


def live(a, worker=None):
    start = perf_counter()
    plan = schedule(DEFAULT_ROOT / "plan.json")
    route = {
        t["item"]["event"]: t["item"]
        for t in plan["tasks"]
        if t["item"]["route_id"] == "route-04"
    }
    first = route["pre_entry"]
    second = route["specular_birth"]
    scenes = DynamicScenes(ASSETS, "full64")
    cfg = scenes.configuration(first)
    encoder = SceneEncoder(cfg)
    # The baseline and optimized broad phases use the identical ray kernels.
    scene_kernel = encoder.scene.static.blocked
    actor_kernel = encoder.vehicle.blocked
    static = EndpointVisibility(scene_kernel)
    moving = EndpointVisibility(actor_kernel)
    world = AnchorWorld(cfg, scenes.vehicle)
    old = BranchWorld(cfg, scenes.vehicle)
    initial = perf_counter() - start

    base = cfg["base_stations"][0]
    bank = []
    for index in range(128):
        frac = (index + 1) / 129
        panels = [1, 6] if index % 2 else [10, 15]
        bank.append(
            [
                constrained_target(
                    cfg,
                    base["id"],
                    base["panels"][k]["id"],
                    [frac * 0.001 * (-1) ** j, 0, 0],
                    [0, 0, frac * 0.0005 * (-1) ** j],
                )
                for j, k in enumerate(panels)
            ]
        )

    output = dict(scene_init_s=initial, phases=[], legacy_comparison_count=0)
    if worker is not None:
        output["cuda"], _ = receive(worker.stdout)
        if output["cuda"] is None:
            raise RuntimeError("Live CUDA worker failed to load")
    idx = anchor_ports(2)
    pack = a.pack / "validation"
    manifest = read(pack / "manifest.json")["paths"]
    for item, counts in ((first, a.counts), (second, [1, max(a.counts)])):
        begin = perf_counter()
        prefix = (item["tick"] - LEAD_TICKS) / 100
        world.advance_to(prefix)
        old.advance_to(prefix)
        snap = world.snapshot()
        prior = old.snapshot()
        if encode(snap) != encode(prior):
            raise ValueError("Mechanical prefix changed")
        prefix_s = perf_counter() - begin

        begin = perf_counter()
        file = pack / (item["id"] + ".npz")
        if sha_file(file) != manifest[item["id"]]:
            raise ValueError("Unexpected sparse anchor archive")
        with np.load(file, allow_pickle=False) as data:
            row = arm_record(data, 0, with_rays=True)
            shared = allocate_measured(row, idx, np.isin(row["rays"]["tx"], idx))
            offsets = data["offsets"]
            anchor = {
                k: data[k]
                for k in ("tx", "query", "delay_s", "carrier_factor", "direct")
            }
        load_s = perf_counter() - begin

        for n in counts:
            start = perf_counter()
            begin = start
            states = [
                execute(world, snap, command, item["tick"]) for command in bank[:n]
            ]
            advance_s = perf_counter() - begin
            begin = perf_counter()
            encoder.scene.static.blocked = static.blocked
            encoder.vehicle.blocked = moving.blocked
            encoder.static_cache.clear()
            encoded, _, elapsed = encoder.encode(cfg, states, None)
            geometry_s = perf_counter() - begin
            begin = perf_counter()
            if worker is not None:
                if float(row["timestamp"]) != float(encoded["timestamp"]):
                    raise ValueError(
                        "The archived Control does not share the query timestamp"
                    )
                gpu = runtime(
                    worker,
                    encoded,
                    anchor,
                    shared["measured"],
                    offsets,
                    a.gpu_repeats,
                    a.tile,
                )
                gpu_wall = perf_counter() - start
            else:
                gpu, gpu_wall = None, None
            begin = perf_counter()
            ref = carrier_factor(dict(encoded, offsets=offsets))
            resid = (
                shared["measured"]
                - row["direct"][:, idx, None] * shared["factor"][:, idx]
            )
            csi = []
            cir_time = 0.0
            for arm, state in enumerate(states):
                q = dict(
                    position=encoded["tx"][arm],
                    factor=ref[arm],
                    timestamp=encoded["timestamp"],
                    angles=np.asarray(state["tx_port_orientations_rad"]),
                )
                los = encoded["direct"][arm, ..., None] * ref[arm]
                if a.anchor == "cir":
                    b = perf_counter()
                    scatter = path_transport(shared, q, 2, offsets)
                    cir_time += perf_counter() - b
                else:
                    scatter = blend(
                        resid, idw(ranges(shared["position"], q["position"]), 2)
                    )
                estimate = optional_exact_anchors(
                    los + scatter, shared["measured"], idx, shared, q
                )
                if not np.isfinite(estimate).all():
                    raise ValueError("Nonfinite live CSI")
                csi.append(estimate)
            elapsed_field = perf_counter() - begin
            record = dict(
                event=item["event"],
                count=n,
                anchor=a.anchor,
                mechanical_s=advance_s,
                shared_prefix_pair_s=prefix_s,
                archive_hash_read_and_select_s=load_s,
                geometry_and_context_s=geometry_s,
                encoder_internal_s=elapsed,
                field_and_readout_s=elapsed_field,
                cir_transport_s=cir_time,
                total_hot_s=perf_counter() - start,
                csi_shape=[n, *csi[0].shape],
                distinct_ports=len(
                    {
                        state["tx_port_positions"].tobytes()
                        if isinstance(state["tx_port_positions"], np.ndarray)
                        else np.asarray(state["tx_port_positions"]).tobytes()
                        for state in states
                    }
                ),
                static_cache_counts=static.counts.tolist(),
                actor_cache_counts=moving.counts.tolist(),
            )
            if record["distinct_ports"] != n:
                raise ValueError("Mechanical branches repeated their port coordinates")
            if gpu is not None:
                record["cuda_tiles"] = gpu
                record["cuda_measured_batch_including_warmup_repeat_s"] = gpu_wall
                record["cuda_single_pass_estimate_s"] = gpu_wall - sum(
                    t["warmup_s"]
                    + sum(t["propagation_s"])
                    - float(np.median(t["propagation_s"]))
                    for t in gpu
                )
                record["total_hot_s"] -= sum(
                    t["pipe_decode_and_repeat_wall_s"] for t in gpu
                )
            output["phases"].append(record)
            print(record, flush=True)
            world.restore(snap)
            if n == max(counts) and item is first:
                begin = perf_counter()
                for i in range(0, n, a.parity_stride):
                    if plain(execute(old, prior, bank[i], item["tick"])) != plain(
                        states[i]
                    ):
                        raise ValueError("Optimized branch changed original mechanics")
                    output["legacy_comparison_count"] += 1
                output["legacy_mechanics_sample_s"] = perf_counter() - begin
                old.restore(prior)
                encoder.scene.static.blocked = scene_kernel
                encoder.vehicle.blocked = actor_kernel
                encoder.static_cache.clear()
                truth, _, old_geo = encoder.encode(cfg, states[:8], None)
                for key in ("query", "direct", "carrier_factor", "delay_s"):
                    np.testing.assert_array_equal(truth[key], encoded[key][:8])
                output["independent_geometry_parity_count"] = min(n, 8)
                output["original_geometry_8_s"] = old_geo
        old.restore(prior)

    output["scope"] = (
        "Legal counterfactuals and archived, same-time sparse Control anchors. "
        "Anchor acquisition excluded; no native retracing and no native labels for these new actions."
    )
    write_json(a.out, output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, default=STUDY / "pack")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--counts", type=int, nargs="+", default=[1, 8, 32, 128])
    p.add_argument("--parity-stride", type=int, default=8)
    p.add_argument("--anchor", choices=["csi", "cir"], default="cir")
    p.add_argument("--gpu-model-dir", type=Path)
    p.add_argument(
        "--torch-python",
        type=Path,
        default=Path("/root/anaconda3/envs/pointnet_gpu/bin/python"),
    )
    p.add_argument("--gpu-repeats", type=int, default=5)
    p.add_argument("--tile", type=int, default=8)
    a = p.parse_args()
    if (
        a.out.exists()
        or min(a.counts) < 1
        or max(a.counts) > 128
        or a.parity_stride < 1
    ):
        p.error("Use a fresh output and 1–128 candidates")
    if a.gpu_model_dir is None:
        live(a)
    else:
        if min(a.tile, a.gpu_repeats) < 1:
            p.error("Positive GPU repeats and tile size required")
        with subprocess.Popen(
            [
                str(a.torch_python),
                str(Path(__file__).with_name("pnwo_anchor_timing.py")),
                str(a.gpu_model_dir),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as worker:
            try:
                live(a, worker)
            finally:
                worker.stdin.close()
            if worker.wait() != 0:
                raise RuntimeError("Live CUDA worker failed")


if __name__ == "__main__":
    main()
