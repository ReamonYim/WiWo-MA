"""Resume the high-budget reference with one CUDA process per state."""

from collections import Counter
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
from scipy.optimize import linear_sum_assignment

import nwt_reference_convergence as native
from nwt_native_results import complex_errors, load_json
from nwt_production import BASE, current_bytes
from wiwo_ma.neural_sim_v3.native import digest, write_json
from wiwo_ma.neural_sim_v3.vehicle import part_materials
from wiwo_ma.platform.config import validate
from wiwo_ma.platform.polarized_paths import reconstruct_cfr


PROFILES = [
    dict(name=f"seed{seed}_{rays}rays", rays=rays, seed=seed)
    for rays in (1_000_000, 2_000_000)
    for seed in (42, 43)
]
WORKER = Path(__file__).with_name("nwt_reference_worker.py")


def native_config(group, profile):
    rt = dict(group.config["rt"], samples_per_src=profile["rays"], seed=profile["seed"])
    return validate(dict(group.config, actors=[], rt=rt))


def cases(groups):
    for profile in PROFILES:
        for group in groups:
            directory = Path(*group.selector.split(":")) / profile["name"]
            for tag in native.TAGS:
                yield directory / tag, group, profile, tag


def verify_payload(path, proof, cfg):
    recorded, channel, tables = native.load_solve(path, proof)
    if (
        recorded != cfg
        or channel.dtype != np.complex64
        or not np.isfinite(channel).all()
    ):
        raise ValueError(f"Unexpected native configuration or CSI: {path}")
    execution = proof.get("execution", {})
    chunk = execution.get("physical_chunk", cfg["rt"]["tx_device_chunk"])
    if (
        channel.shape != (40, 1, 64, cfg["radio"]["num_subcarriers"])
        or list(channel.shape) != proof["H_shape"]
    ):
        raise ValueError(f"Invalid Full64 shape: {path}")
    ports = channel.shape[2]
    with np.load(path / "channel.npz", allow_pickle=False) as data:
        if data["rx_valid"].shape != channel.shape[:2] or not data["rx_valid"].all():
            raise ValueError(f"Invalid Full64 receiver mask: {path}")
    expected = [f"paths-{first:05d}.npz" for first in range(0, ports, chunk)]
    if (
        sorted(proof["paths"]) != expected
        or sorted(p.name for p in path.glob("paths-*.npz")) != expected
    ):
        raise ValueError(f"Incomplete or extra TX path shards: {path}")
    for first, name, table in zip(
        range(0, ports, chunk), expected, tables, strict=True
    ):
        metadata = proof["paths"][name]
        tx = table["tx_port"]
        if (
            (path / name).stat().st_size != metadata["bytes"]
            or len(tx) != metadata["rows"]
            or not np.all((tx >= first) & (tx < first + chunk))
        ):
            raise ValueError(f"Invalid path shard coverage: {path / name}")
    return channel, tables


def compare_partitions(reference, candidate):
    """Check all paths as a multiset, including duplicate finite identities."""
    a, paths_a = reference
    b, paths_b = candidate
    np.testing.assert_allclose(b, a, rtol=3e-5, atol=2e-10)
    score = complex_errors(b.astype(complex), a.astype(complex))
    if score["nmse"] > 1e-12:
        raise ValueError(
            "TX partition changed coherent CSI above the reference tolerance"
        )
    left, right = native.path_rows(paths_a), native.path_rows(paths_b)
    counts = Counter({key: len(rows) for key, rows in left.items()})
    if counts != Counter({key: len(rows) for key, rows in right.items()}):
        raise ValueError("TX partition changed path identities or multiplicity")
    max_vertex = max_delay = max_coefficient = 0.0
    # Resolve coincident records by geometry, delay and complex coefficient.
    # Geometry-only assignment can pair duplicate records in the wrong order.
    for key, lhs in left.items():
        rhs = right[key]
        a_vertex, a_cir, a_delay = (np.asarray(x) for x in zip(*lhs, strict=True))
        b_vertex, b_cir, b_delay = (np.asarray(x) for x in zip(*rhs, strict=True))
        dv = np.max(np.abs(a_vertex[:, None] - b_vertex[None]), axis=(2, 3), initial=0)
        dc = np.abs(a_cir[:, None] - b_cir[None])
        dt = np.abs(a_delay[:, None] - b_delay[None])
        tolerance = 2e-10 + 3e-5 * np.abs(a_cir[:, None])
        worst = np.maximum(np.maximum(dv / 1e-3, dt / 1e-12), dc / tolerance)
        try:
            i, j = linear_sum_assignment(np.where(worst <= 1, worst, np.inf))
        except ValueError as err:
            raise ValueError(
                f"TX partition changed CIR geometry or coefficients at {key}"
            ) from err
        max_vertex = max(max_vertex, float(dv[i, j].max(initial=0)))
        max_delay = max(max_delay, float(dt[i, j].max(initial=0)))
        max_coefficient = max(max_coefficient, float(dc[i, j].max(initial=0)))
    return dict(
        csi_nmse=score["nmse"],
        strict_identities=len(counts),
        paired_rows=counts.total(),
        repeated_identities=sum(n > 1 for n in counts.values()),
        maximum_vertex_coordinate_m=max_vertex,
        maximum_delay_s=max_delay,
        maximum_complex_CIR_error=max_coefficient,
    )


def verify_commits(output, manifest, groups, *, metrics=False):
    expected = {key.as_posix(): (g, p, tag) for key, g, p, tag in cases(groups)}
    if manifest["profiles"] != PROFILES or set(manifest["solves"]) - set(expected):
        raise ValueError("Unexpected native extension receipt")
    result = {}
    for key, proof in manifest["solves"].items():
        group, profile, tag = expected[key]
        directory = output / key
        if (
            manifest["source_groups"].get(group.selector) != group.proof
            or load_json(directory.parent.parent / f"{tag}-frozen-physical.json")
            != group.frames[tag].physical
        ):
            raise ValueError(f"Frozen state changed: {key}")
        channel, tables = verify_payload(
            directory, proof, native_config(group, profile)
        )
        certification = proof.get("tx_split_validation")
        if proof.get("execution", {}).get("physical_chunk", 4) != 4:
            benchmark_id = f"{group.selector}:seed{profile['seed']}"
            receipt = manifest.get("tx_split_validations", {}).get(benchmark_id)
            if (
                not receipt
                or certification != receipt["sha256"]
                or digest(output / receipt["path"]) != certification
            ):
                raise ValueError(f"Missing or changed split equivalence receipt: {key}")
        if metrics:
            result[key] = dict(
                CSI_sha256=proof["CSI_sha256"],
                CSI_shape=list(channel.shape),
                CSI_dtype=str(channel.dtype),
                path_files=len(tables),
                path_rows=sum(len(t["user"]) for t in tables),
                path_sha256={k: v["sha256"] for k, v in proof["paths"].items()},
                CIR_to_CFR_NMSE=complex_errors(
                    reconstruct_cfr(tables, native_config(group, profile)), channel
                )["nmse"],
                allocator_watermark_bytes=proof["allocator_watermark_bytes"],
                solve_wall_s=proof["solve_wall_s"],
            )
    return result


class IsolatedFailure(RuntimeError):
    def __init__(self, stage, receipt):
        self.receipt = receipt
        super().__init__(
            f"{receipt.get('error', 'Worker failed')}. Diagnostic directory: {stage}"
        )


class Campaign:
    def __init__(self, args, output, manifest):
        self.args = args
        self.output = output
        self.manifest = manifest
        self.started = perf_counter()
        self.attempts = output / ".memory-attempts"
        self.attempts.mkdir(exist_ok=True)

    def save(self):
        write_json(self.output / "run.json", self.manifest)

    def launch(self, key, cfg, chunk, *, check_sampler=False):
        left = self.args.max_seconds - (perf_counter() - self.started)
        if left <= 0:
            raise TimeoutError("Native resume campaign wall cap")
        if current_bytes(self.output) >= self.args.disk_mib * 2**20:
            raise RuntimeError("Native resume disk cap")
        prefix = "-".join(key.parts) + f"-tx{chunk}-"
        physical = (
            self.output / key
        ).parent.parent / f"{key.name}-frozen-physical.json"
        job = dict(
            root=str(self.output),
            physical_path=str(physical),
            physical_sha256=digest(physical),
            config=cfg,
            chunk=chunk,
            check_sampler=check_sampler,
            allocator_mib=self.args.allocator_mib,
            disk_mib=self.args.disk_mib,
        )
        for previous in sorted(self.attempts.glob(prefix + "*")):
            receipt = previous / "worker-result.json"
            if (
                receipt.is_file()
                and (previous / "data").is_dir()
                and load_json(previous / "job.json") == job
            ):
                proof = load_json(receipt)
                if proof["execution"]["worker_source_sha256"] == digest(WORKER):
                    verify_payload(previous / "data", proof, cfg)
                    print(
                        f"Reuse verified staged solve {key} width {chunk}", flush=True
                    )
                    return previous, proof
        stage = self.attempts / (prefix + uuid4().hex[:10])
        stage.mkdir()
        write_json(stage / "job.json", job)
        print(f"{key} TX execution width {chunk} (new CUDA process)", flush=True)
        with (stage / "worker.log").open("w") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", str(WORKER), "--job", str(stage / "job.json")],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                code = child.wait(timeout=left)
            except BaseException:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                raise
        if code != 0:
            failure = stage / "failure.json"
            info = (
                load_json(failure)
                if failure.exists()
                else {"error": f"Worker exited with status {code}"}
            )
            raise IsolatedFailure(stage, info)
        proof = load_json(stage / "worker-result.json")
        verify_payload(stage / "data", proof, cfg)
        if proof["allocator_watermark_bytes"] >= self.args.allocator_mib * 2**20:
            raise ValueError("Worker result exceeds the frozen allocator protection")
        return stage, proof

    def certify_split(self, key, group, profile, cfg):
        split2 = self.launch(key, cfg, 2, check_sampler=True)
        split1 = self.launch(key, cfg, 1, check_sampler=True)
        profile_1m = next(
            p
            for p in PROFILES
            if p["rays"] == 1_000_000 and p["seed"] == profile["seed"]
        )
        fixture = next((g for g in self.groups if ":validation:" in g.selector), None)
        if fixture is None:
            raise ValueError(
                "TX split validation requires the newly acquired validation 1M control"
            )
        old_key = Path(*fixture.selector.split(":")) / profile_1m["name"] / "control"
        old_proof = self.manifest["solves"][old_key.as_posix()]
        low_cfg = native_config(fixture, profile_1m)
        if old_proof.get("execution", {}).get("physical_chunk", 4) != 4:
            raise ValueError(
                "Split comparison requires the committed 1M four-source control"
            )
        low = self.launch(old_key, low_cfg, 2, check_sampler=True)
        checked = []
        for (stage, proof), (rhs, rhs_proof), config in (
            (low, (self.output / old_key, old_proof), low_cfg),
            (split1, (split2[0] / "data", split2[1]), cfg),
        ):
            if not proof["execution"]["rng_probe"]:
                raise ValueError("Missing native sampler verification")
            comparison = compare_partitions(
                verify_payload(rhs, rhs_proof, config),
                verify_payload(stage / "data", proof, config),
            )
            checked.append(
                dict(
                    **comparison,
                    archive_or_diagnostic=str(rhs.relative_to(self.output)),
                    split_diagnostic=str(stage.relative_to(self.output)),
                    reference_CSI_sha256=rhs_proof["CSI_sha256"],
                    candidate_CSI_sha256=proof["CSI_sha256"],
                )
            )
        if not split2[1]["execution"]["rng_probe"]:
            raise ValueError(
                "Missing native sampler verification for production TX width"
            )
        report_path = split2[0] / "partition-proof.json"
        write_json(
            report_path,
            dict(
                status="passed",
                native_four_source_1M_vs_two=checked[0],
                two_source_vs_one_source_2M=checked[1],
                two_source_2M_commit_path=key.as_posix(),
                candidate_budget_per_source=cfg["rt"]["max_num_paths_per_src"],
                unchanged_receiver_order=True,
                logical_sampler="TEA(seed, original source-major ray lane) + PCG32",
                full_width_2M_baseline_available=False,
                worker_source_sha256=digest(WORKER),
            ),
        )
        certification = dict(
            path=str(report_path.relative_to(self.output)), sha256=digest(report_path)
        )
        self.manifest.setdefault("tx_split_validations", {})[
            f"{group.selector}:seed{profile['seed']}"
        ] = certification
        self.save()
        return split2

    def acquisition(self, key, group, profile, cfg):
        if profile["rays"] == 2_000_000 and self.manifest.get("four_source_2m_limited"):
            if self.args.verified_tx_split:
                return self.partition_acquisition(key, group, profile, cfg)
        try:
            return self.launch(key, cfg, 4)
        except IsolatedFailure as exc:
            if (
                profile["rays"] != 2_000_000
                or not self.args.verified_tx_split
                or not exc.receipt.get("allocator_limited")
                or exc.receipt.get("phase")
                not in {
                    "path_solver",
                    "cfr",
                    "path_export",
                    "before_release",
                    "after_cache_flush",
                }
            ):
                raise
            self.manifest["four_source_2m_limited"] = dict(
                key=key.as_posix(), **exc.receipt
            )
            self.save()
            return self.partition_acquisition(key, group, profile, cfg)

    def partition_acquisition(self, key, group, profile, cfg):
        validations = self.manifest.get("tx_split_validations", {})
        case_id = f"{group.selector}:seed{profile['seed']}"
        if case_id in validations:
            receipt = validations[case_id]
            path = self.output / receipt["path"]
            if digest(path) != receipt["sha256"] or load_json(path)[
                "worker_source_sha256"
            ] != digest(WORKER):
                raise ValueError(
                    "TX split proof changed since the numeric equivalence test"
                )
            stage, proof = self.launch(key, cfg, 2)
        else:
            stage, proof = self.certify_split(key, group, profile, cfg)
        proof["tx_split_validation"] = self.manifest["tx_split_validations"][case_id][
            "sha256"
        ]
        return stage, proof

    def run(self, groups):
        self.groups = groups
        attempt = dict(
            start_committed=len(self.manifest["solves"]),
            strategy="fresh CUDA process per state",
        )
        self.manifest["attempts"].append(attempt)
        self.manifest.update(status="running")
        self.save()
        try:
            for key, group, profile, tag in cases(groups):
                if key.as_posix() in self.manifest["solves"]:
                    continue
                cfg = native_config(group, profile)
                path = self.output / key
                path.parent.mkdir(parents=True, exist_ok=True)
                if (path / "state-receipt.json").exists():
                    proof = load_json(path / "state-receipt.json")
                    candidate = dict(self.manifest, solves={key.as_posix(): proof})
                    verify_commits(self.output, candidate, groups)
                else:
                    if path.exists():
                        path.rename(self.attempts / f"orphan-{uuid4().hex}")
                    stage, proof = self.acquisition(key, group, profile, cfg)
                    data = stage / "data"
                    channel, _ = verify_payload(data, proof, cfg)
                    proof["relative_to_frozen_CSI"] = complex_errors(
                        channel, group.frames[tag].channel
                    )
                    for name in (
                        "memory-trace.jsonl",
                        "memory-samples.json",
                        "worker.log",
                    ):
                        if (stage / name).exists():
                            shutil.copy2(stage / name, data / name)
                    write_json(data / "state-receipt.json", proof)
                    data.rename(path)
                self.manifest["solves"][key.as_posix()] = proof
                self.save()
                print(f"Committed {key} in {proof['solve_wall_s']:.3f}s", flush=True)
            self.manifest.update(status="completed")
        except BaseException as exc:
            self.manifest.update(
                status="interrupted", error=f"{type(exc).__name__}: {exc}"
            )
            raise
        finally:
            attempt.update(
                end_committed=len(self.manifest["solves"]),
                status=self.manifest["status"],
                wall_s=perf_counter() - self.started,
            )
            self.manifest["total_native_wall_s"] = sum(
                row.get("wall_s", 0.0) for row in self.manifest["attempts"]
            )
            if self.manifest["status"] == "completed":
                self.manifest.pop("error", None)
            else:
                attempt["error"] = self.manifest.get("error")
            self.save()


def run_isolated(args):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.isdecimal() or args.allocator_mib != 32768:
        raise ValueError("Bind one CUDA device and use the frozen 32768 MiB cap")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    current = output / "run.json"
    fixed = dict(
        schema=native.SCHEMA,
        cuda_visible_device=visible,
        groups=args.groups,
        profiles=PROFILES,
        tags=list(native.TAGS),
    )
    if current.exists():
        manifest = load_json(current)
        if any(manifest.get(k) != v for k, v in fixed.items()):
            raise ValueError("Resume provenance differs")
        if manifest.get("error") and manifest["attempts"]:
            manifest["attempts"][-1].setdefault("error", manifest["error"])
    else:
        manifest = dict(**fixed, attempts=[], solves={}, source_groups={}, status="new")
    groups = list(native.frozen_groups(args.groups))
    verify_commits(output, manifest, groups)
    if manifest["status"] == "completed":
        if len(manifest["solves"]) != len(list(cases(groups))):
            raise ValueError("Completed campaign is missing native states")
        return
    for group in groups:
        prefix = output / Path(*group.selector.split(":"))
        prefix.mkdir(parents=True, exist_ok=True)
        for tag, frame in group.frames.items():
            path = prefix / f"{tag}-frozen-physical.json"
            if path.exists():
                if load_json(path) != frame.physical:
                    raise ValueError(
                        f"Existing frozen physical snapshot differs: {path}"
                    )
            else:
                write_json(path, frame.physical)
        manifest["source_groups"][group.selector] = group.proof
    if not (output / "nominal-materials.json").exists():
        write_json(
            output / "nominal-materials.json",
            part_materials(
                load_json(BASE / "town-assets/vehicle-receipt.json"), 2.8e9, "nominal"
            ),
        )
    manifest["caps"] = dict(
        seconds=args.max_seconds,
        disk_mib=args.disk_mib,
        allocator_mib=args.allocator_mib,
    )

    def stop(*_):
        raise TimeoutError("Bounded isolated convergence signal")

    signal.signal(signal.SIGTERM, stop)
    Campaign(args, output, manifest).run(groups)
