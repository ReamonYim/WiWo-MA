"""Bounded, read-only-to-the-corpus ray-budget study on frozen paired states."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import signal
from time import perf_counter
from uuid import uuid4

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from nwt_cost_probe import solve
from nwt_group_store import sha_file, table_dict
from nwt_native_results import complex_errors, evaluate_actions, load_json
from nwt_production import BASE, P, RUN_ROOT, current_bytes, read_schedule
from wiwo_ma.neural_sim.experiment import rates
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v2.train import percentiles
from wiwo_ma.neural_sim_v3.native import nmse, write_json
from wiwo_ma.neural_sim_v3.vehicle import expand_parts, install_actor, part_materials
from wiwo_ma.platform.config import ROOT, fingerprint, frequency_offsets, validate
from wiwo_ma.platform.native_rt import NativeRT
from wiwo_ma.platform.path_capture import canonical_paths
from wiwo_ma.platform.polarized_paths import reconstruct_cfr

DEFAULT_GROUPS = (
    "reduced:validation:validation-000000",
    "full64:train:train-000001",
    "full64:validation:validation-000000",
)
TAGS = ("control", "positive", "combined")
# Labels and setting identity are separate so a same-seed repetition is explicit.
PROFILE_ROWS = (
    ("nominal", 100_000, 42),
    ("repeat", 100_000, 42),
    ("seed43_100k", 100_000, 43),
    ("seed42_200k", 200_000, 42),
    ("seed43_200k", 200_000, 43),
    ("seed42_500k", 500_000, 42),
    ("seed43_500k", 500_000, 43),
)
SCHEMA = "nwt-native-ray-budget-convergence-1"


@dataclass
class FrozenState:
    physical: dict
    channel: np.ndarray
    offsets: np.ndarray
    tables: list
    controls: list


@dataclass
class FrozenGroup:
    selector: str
    config: dict
    frames: dict
    proof: dict


def frozen_groups(selectors):
    if len(set(selectors)) != len(selectors):
        raise ValueError("Select each frozen group once")
    schedule = read_schedule()
    eligible = {(t["scale"], t["item"]["split"], t["item"]["id"]): t
                for t in schedule["tasks"] if t["item"]["split"] in ("train", "validation")}
    release = load_json(RUN_ROOT/"merged"/"manifest.json")
    if (release["n_groups"], release["states"], release["path_labeled_states"]) != (84, 504, 269):
        raise ValueError("Require the original verified 504-state release")
    verified = {}
    for selector in selectors:
        parts = tuple(selector.split(":"))
        if parts not in eligible:
            raise ValueError(f"Use a frozen train/validation selector: {selector}")
        scale, split, group_id = parts
        item = eligible[parts]
        fold = release["folds"][f"{scale}/{split}"]
        h5 = RUN_ROOT/"merged"/scale/split/"native.h5"
        if h5 not in verified:
            verified[h5] = sha_file(h5)
        if verified[h5] != fold["merged_h5_sha256"] or group_id not in fold["groups"]:
            raise ValueError(f"Original CSI or fold identity changed: {selector}")
        with h5py.File(h5, "r") as source:
            group = source[group_id]
            if (not source.attrs["complete"] or not group.attrs["complete"]
                    or source.attrs["split"] != split
                    or source.attrs["plan_sha256"] != item["plan_sha256"]
                    or json.loads(group.attrs["environment"]) != item["item"]):
                raise ValueError(f"Original group identity changed: {selector}")
            cfg = json.loads(group.attrs["config"])
            digest = fingerprint(cfg)
            if (cfg["rt"]["seed"], cfg["rt"]["samples_per_src"]) != (42, 100_000):
                raise ValueError(f"Unexpected production ray profile: {selector}")
            rows = {}
            state_proof = {}
            for tag in TAGS:
                node = group[tag]
                physical_json = node["physical_json"].asstr()[()]
                state = json.loads(physical_json)
                channel = node["H"][:]
                valid = node["rx_valid"][:]
                offsets = node["frequency_offsets_hz"][:]
                paths = ([table_dict(node["path_tables"][k]) for k in sorted(node["path_tables"], key=int)]
                         if "path_tables" in node else [])
                if (state["configuration_sha256"] != digest or not np.isfinite(channel).all()
                        or not valid.all() or channel.dtype != np.complex64):
                    raise ValueError(f"Invalid frozen input: {selector}/{tag}")
                np.testing.assert_array_equal(offsets, frequency_offsets(cfg))
                if paths:
                    np.testing.assert_allclose(reconstruct_cfr(paths, cfg), channel, rtol=3e-5, atol=2e-10)
                rows[tag] = FrozenState(state, channel, offsets, paths, json.loads(node.attrs["commands"]))
                state_proof[tag] = dict(timestamp_s=state["timestamp"], H_shape=list(channel.shape),
                                        archived_path_rows=sum(len(p["user"]) for p in paths),
                                        commands=rows[tag].controls)
            reference = rows["control"].physical
            for tag in TAGS[1:]:
                query = rows[tag].physical
                for key in ("timestamp", "rx_port_positions", "rx_port_orientations_rad", "actors"):
                    if query[key] != reference[key]:
                        raise ValueError(f"Nonpaired environment at {selector}/{tag}: {key}")
                if (query["tx_port_positions"] == reference["tx_port_positions"]
                        and query["tx_port_orientations_rad"] == reference["tx_port_orientations_rad"]):
                    raise ValueError(f"Unchanged action at {selector}/{tag}")
                if not rows[tag].controls or not all(p["completed"] for p in query["mechanics"]):
                    raise ValueError(f"Missing or unsettled command at {selector}/{tag}")
        proof = dict(selector=selector, cohort=item["item"]["cohort"], route=item["item"]["route"],
                     native_fold=str(h5.relative_to(ROOT)), native_fold_sha256=verified[h5],
                     production_plan_sha256=item["plan_sha256"], physical_config_sha256=digest,
                     members=state_proof)
        yield FrozenGroup(selector, cfg, rows, proof)


def load_solve(directory, proof):
    cfg = load_json(directory/"native-config.json")
    channel_path = directory/"channel.npz"
    if sha_file(channel_path) != proof["CSI_sha256"]:
        raise ValueError(f"Changed native CSI: {directory}")
    with np.load(channel_path, allow_pickle=False) as saved:
        channel = saved["H"]
        np.testing.assert_array_equal(saved["frequency_offsets_hz"], frequency_offsets(cfg))
    tables = []
    for filename, expected in sorted(proof["paths"].items()):
        path = directory/filename
        if sha_file(path) != expected["sha256"]:
            raise ValueError(f"Changed path table: {path}")
        with np.load(path, allow_pickle=False) as archive:
            tables.append(dict(archive.items()))
    if not tables:
        raise ValueError(f"Missing original solver paths: {directory}")
    np.testing.assert_allclose(reconstruct_cfr(tables, cfg), channel, rtol=3e-5, atol=2e-10)
    return cfg, channel, tables


def count_match(reference, query):
    common = sum((reference & query).values())
    found = sum(query.values())
    wanted = sum(reference.values())
    return dict(reference=wanted, query=found, matched=common,
                recall=common/wanted if wanted else None,
                precision=common/found if found else None,
                jaccard=common/(wanted+found-common) if wanted+found-common else None)


def path_rows(tables):
    result = defaultdict(list)
    for table in tables:
        for key, indices in canonical_paths(table).items():
            for i in indices:
                count = len(key[-1])
                result[key].append((table["vertices"][i, :count].astype(np.float64),
                                    complex(table["coefficient"][i]), float(table["delay_s"][i])))
    return dict(result)


def min_vertex_pairs(ref, cur):
    for key in ref.keys() & cur.keys():
        a, b = ref[key], cur[key]
        if len(key[-1]):
            left = np.stack([row[0].reshape(-1) for row in a])
            right = np.stack([row[0].reshape(-1) for row in b])
            error = cdist(left, right)/np.sqrt(len(key[-1]))
        else:
            error = np.zeros((len(a), len(b)))
        # Repeated identical keys remain separate rows. A tied assignment
        # supplies a representative decomposition but is not an identity proof.
        i, j = linear_sum_assignment(error)
        for m, n in zip(i, j, strict=True):
            e = error[m, n]
            if e <= .001:
                ambiguous = np.count_nonzero(abs(error[m]-e)<=1e-7)>1 or np.count_nonzero(abs(error[:,n]-e)<=1e-7)>1
                yield key, a[m], b[n], e, ambiguous


def path_comparison(ref, cur):
    # Keep strict primitive identity and relaxed interaction-word identity apart.
    strict_ref = Counter({key: len(terms) for key, terms in ref.items()})
    strict_cur = Counter({key: len(terms) for key, terms in cur.items()})
    word_ref, word_cur = Counter(), Counter()
    common, paired_delays, paired_phases = [], [], []
    ambiguous_matches = 0
    relaxed = lambda key: (*key[:3], tuple((k, name) for k, name, _ in key[-1]))
    for key, count in strict_ref.items():
        word_ref[relaxed(key)] += count
    for key, count in strict_cur.items():
        word_cur[relaxed(key)] += count
    for _, a, b, error, ambiguous in min_vertex_pairs(ref,cur):
        common.append(error)
        ambiguous_matches += int(ambiguous)
        paired_delays.append(abs(a[2]-b[2]))
        if abs(a[1]) > 0 and abs(b[1]) > 0:
            paired_phases.append(abs(np.angle(a[1]*b[1].conjugate())))
    multi = lambda counts: dict(qualified_keys=sum(n > 1 for n in counts.values()),
                                extra_rows=sum(n-1 for n in counts.values()),
                                largest_slots=max(counts.values(), default=0))
    return dict(strict_unique=count_match(Counter(ref.keys()), Counter(cur.keys())),
                strict_multiset=count_match(strict_ref, strict_cur),
                interaction_word_multiset=count_match(word_ref, word_cur),
                reference_multiplicity=multi(strict_ref), query_multiplicity=multi(strict_cur),
                vehicle_strict_multiset=count_match(
                    Counter({k:n for k,n in strict_ref.items() if any("nwt_vehicle" in v[1] for v in k[-1])}),
                    Counter({k:n for k,n in strict_cur.items() if any("nwt_vehicle" in v[1] for v in k[-1])})),
                matched_within_1mm=len(common), ambiguous_geometric_assignments=ambiguous_matches,
                matched_vertex_rmse_m=percentiles(common),
                matched_delay_abs_s=percentiles(paired_delays), matched_phase_abs_rad=percentiles(paired_phases))


def coherent_support_decomposition(h_ref, h_cur, ref, cur, offsets):
    """Allocate native-to-native differences by paired and newly found slots."""
    matched_ref = np.zeros_like(h_ref, dtype=np.complex128)
    matched_cur = np.zeros_like(h_cur, dtype=np.complex128)
    for key,a,b,_,_ in min_vertex_pairs(ref,cur):
        for target,record in ((matched_ref,a),(matched_cur,b)):
            _,coefficient,delay = record
            target[key[:3]] += coefficient*np.exp(-2j*np.pi*delay*offsets)
    fields = dict(matched_field_change=matched_cur-matched_ref,
                  query_unmatched_field=h_cur-matched_cur,
                  removed_reference_field=matched_ref-h_ref)
    norm = max(float(np.sum(abs(h_ref.astype(np.complex128))**2)),1e-30)
    energies = {name:float(np.vdot(v,v).real)/norm for name,v in fields.items()}
    entire = nmse(h_cur.astype(np.complex128),h_ref.astype(np.complex128))
    return dict(normalized_incoherent_component_energy=energies,
                normalized_full_coherent_difference=entire,
                normalized_cross_term=entire-sum(energies.values()),
                scope="Retrospective native slot attribution only, using original CIR coefficients and delays.")


def compare_states(reference, current, repeat_floor):
    before = {tag:reference[tag][0] for tag in TAGS}
    now = {tag:current[tag][0] for tag in TAGS}
    decisions = evaluate_actions(before, now, repeat_floor)
    raw_deltas = {}
    ctrl_ref, ctrl_now = before["control"].astype(np.complex128), now["control"].astype(np.complex128)
    for tag in TAGS[1:]:
        x,y = before[tag].astype(np.complex128)-ctrl_ref, now[tag].astype(np.complex128)-ctrl_now
        raw_deltas[tag] = dict(relative_error=nmse(y,x),
                               reference_delta_energy=float(np.vdot(x, x).real),
                               comparison_delta_energy=float(np.vdot(y, y).real),
                               reference_action_energy_fraction=nmse(before[tag], before["control"]))
    return dict(absolute={tag:complex_errors(now[tag], before[tag]) for tag in TAGS},
                raw_action_delta=raw_deltas, decisions=decisions,
                comparison_native_rewards={tag:rates(now[tag])[0] for tag in TAGS},
                path_identity={tag:path_comparison(reference[tag][1], current[tag][1])
                               for tag in TAGS if reference[tag][1] is not None and current[tag][1] is not None})


def compare_run(folder):
    run = load_json(folder/"run.json")
    if run["schema"] != SCHEMA:
        raise ValueError("Not a paired native convergence run")
    output = dict(schema=SCHEMA, status=run["status"], groups={}, caps=run["caps"],
                  run_sha256=sha_file(folder/"run.json"),
                  scope="Fixed production train/validation geometry. Noise and finite-budget evidence, not a ground-truth certificate.")
    for group in frozen_groups(run["groups"]):
        scale, split, gid = group.selector.split(":")
        prefix = Path(scale)/split/gid
        root = folder/prefix
        original = {tag:(x.channel, path_rows(x.tables) if x.tables else None) for tag,x in group.frames.items()}
        profiles = {"frozen_100k":original}
        incomplete = []
        for profile in run["profiles"]:
            name = profile["name"]
            keys = [(prefix/name/tag).as_posix() for tag in TAGS]
            if not all(k in run["solves"] for k in keys):
                incomplete.append(name)
                continue
            frames = {}
            for tag, key in zip(TAGS, keys, strict=True):
                cfg, csi, tables = load_solve(root/name/tag, run["solves"][key])
                wanted = validate(dict(group.config, actors=[]))
                wanted["rt"].update(samples_per_src=profile["rays"], seed=profile["seed"])
                if cfg != wanted:
                    raise ValueError(f"Solution settings changed: {key}")
                frames[tag] = csi, path_rows(tables)
            profiles[name] = frames
        same_seed = max((nmse(profiles["repeat"][tag][0], profiles["nominal"][tag][0]) for tag in TAGS), default=0.) if (
            "repeat" in profiles and "nominal" in profiles) else None
        # Same-seed repeat estimates the online-independent numerical floor.
        # Alternate seed and budget effects are reported separately.
        floor = same_seed or 0.
        high = next((p["name"] for p in sorted(run["profiles"], key=lambda p: -p["rays"])
                    if p["seed"] == 42 and p["name"] in profiles), None)
        refs = dict(to_frozen_100k="frozen_100k")
        if high:
            refs["to_highest_completed_seed42"] = high
        comparisons = {label:{name:compare_states(profiles[reference], frames, floor)
                              for name, frames in profiles.items() if name!=reference}
                       for label,reference in refs.items()}
        same_budget = {}
        for p in run["profiles"]:
            source = p["name"]
            if p["seed"] != 43 or source not in profiles:
                continue
            match = next((q["name"] for q in run["profiles"] if q["seed"]==42 and q["rays"]==p["rays"]), None)
            if match in profiles:
                same_budget[str(p["rays"])] = compare_states(profiles[match], profiles[source], floor)
        motion_support = {label:{tag:path_comparison(frames["control"][1],frames[tag][1])
                                 for tag in TAGS[1:] if frames["control"][1] is not None
                                 and frames[tag][1] is not None}
                          for label,frames in profiles.items()}
        output["groups"][group.selector] = dict(**group.proof, highest_completed_seed42=high,
                                                same_seed_repeat_csi_nmse_max=same_seed,
                                                completed_profiles=list(profiles)[1:], incomplete_profiles=incomplete,
                                                comparisons=comparisons, same_budget_seed_sensitivity=same_budget,
                                                native_control_to_action_path_changes=motion_support)
    return output


def archive_analysis():
    """Read-only audit of the existing reduced cost probe, not a new paired RT run."""
    base = P/"cost-gpu-0"
    run = load_json(base/"run.json")
    root = base/"reduced"/"moving_with_joint_action"
    records = {"100k_seed42":("complete_paths", run["cases"]["reduced"]["poses"][
                                            "moving_with_joint_action"]["complete_export"]),
               "100k_seed43":("alternate_seed", run["spectral_probes"]["alternate_seed"]),
               "200k_seed42":("higher_ray_budget", run["spectral_probes"]["higher_ray_budget"])}
    results = {}
    for name, (folder, proof) in records.items():
        config, channel, tables = load_solve(root/folder, proof)
        results[name] = config, channel, path_rows(tables)
    ref_cfg, ref_channel, ref_paths = results["100k_seed42"]
    contrasts = {}
    for name, (cfg, h, paths) in results.items():
        expected = dict(cfg, rt=dict(cfg["rt"], seed=42, samples_per_src=100_000))
        if expected != ref_cfg:
            raise ValueError("Archived settings changed outside the tested seed/ray budget")
        contrasts[name] = dict(seed=cfg["rt"]["seed"], rays=cfg["rt"]["samples_per_src"],
                               coherent_CSI=complex_errors(h, ref_channel),
                               identity_and_multiplicity=path_comparison(ref_paths, paths),
                               coherent_support_attribution=coherent_support_decomposition(
                                   ref_channel,h,ref_paths,paths,frequency_offsets(cfg).astype(np.float64)),
                               solver_wall_s=records[name][1]["solve_wall_s"])
    case = run["cases"]["reduced"]["poses"]["moving_with_joint_action"]
    csi_only = root/"csi_only"/"channel.npz"
    if sha_file(csi_only) != case["warm_CSI_only"]["CSI_sha256"]:
        raise ValueError("Changed archived CSI-only repeat")
    with np.load(csi_only, allow_pickle=False) as archive:
        same_seed = complex_errors(archive["H"], ref_channel)
    return dict(schema=SCHEMA, source_receipt_sha256=sha_file(base/"run.json"),
                source_physical_state_sha256=sha_file(root/"physical-state.json"),
                scope="One reduced pose with the same geometry. No cross-budget Control/Action or decision inference.",
                same_seed_csi_only_vs_export= same_seed, experiments=contrasts)


def run_profiles(args):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("Bind exactly one previously calibrated device with CUDA_VISIBLE_DEVICES")
    output = args.out.resolve()
    if not output.is_relative_to(RUN_ROOT/"accelerated"/"physics-study"):
        raise ValueError("Use a fresh study directory under corpus-504/accelerated/physics-study")
    resume = getattr(args, "resume", False)
    output.mkdir(parents=True, exist_ok=resume)
    start = perf_counter()
    rows = [*PROFILE_ROWS, *((f"seed{seed}_{n}rays", n, seed) for n in args.extra_rays for seed in (42, 43))]
    report = dict(schema=SCHEMA, status="running", cuda_visible_device=visible, groups=args.groups,
                  profiles=[dict(name=name, rays=rays, seed=seed) for name, rays, seed in rows],
                  tags=list(TAGS), solves={}, source_groups={}, attempts=[],
                  caps=dict(seconds=args.max_seconds, disk_mib=args.disk_mib, allocator_mib=args.allocator_mib))
    receipt = output/"run.json"
    if receipt.exists():
        previous = load_json(receipt)
        for key in ("schema", "cuda_visible_device", "groups", "profiles", "tags"):
            if previous[key] != report[key]:
                raise ValueError(f"Resume provenance differs: {key}")
        report.update(solves=previous["solves"], source_groups=previous["source_groups"],
                      attempts=previous.get("attempts", []))
        if previous["status"] == "completed":
            if len(report["solves"]) != len(args.groups) * len(rows) * len(TAGS):
                raise ValueError("Completed convergence receipt is missing states")
            for key, proof in report["solves"].items():
                load_solve(output/key, proof)
            return
    attempt = dict(start_committed=len(report["solves"]), budget_s=args.max_seconds)
    report["attempts"].append(attempt)
    write_json(output/"run.json", report)
    engine = None

    def stop(*_):
        raise TimeoutError("Bounded native convergence signal")

    def check():
        if perf_counter()-start >= args.max_seconds:
            raise TimeoutError("Native convergence wall cap")
        if (current_bytes(output) >= args.disk_mib*2**20 or shutil.disk_usage(output).free < 256*2**20):
            raise RuntimeError("Native convergence disk cap or filesystem reserve")
        if engine and engine.dr.detail.malloc_watermark(engine.dr.JitBackend.CUDA) >= args.allocator_mib*2**20:
            raise RuntimeError("Native convergence Dr.Jit watermark cap")

    signal.signal(signal.SIGTERM, stop)
    try:
        from mitsuba import set_variant

        set_variant("cuda_ad_mono_polarized")
        assets = BASE/"town-assets"
        vehicle = Vehicle(assets/"vehicle-receipt.json")
        material = part_materials(load_json(assets/"vehicle-receipt.json"), 2.8e9, "nominal")
        write_json(output/"nominal-materials.json", material)
        current_scale = None
        for group in frozen_groups(args.groups):
            scale, split, name = group.selector.split(":")
            root = output/scale/split/name
            root.mkdir(parents=True, exist_ok=resume)
            if group.selector in report["source_groups"] and report["source_groups"][group.selector] != group.proof:
                raise ValueError("Source geometry changed across attempts")
            report["source_groups"][group.selector] = group.proof
            native = validate(dict(group.config, actors=[]))
            if current_scale != scale:
                if engine:
                    engine.close()
                    engine = None
                engine = NativeRT(native, check_budget=check)
                install_actor(engine, vehicle, material)
                current_scale = scale
            for tag, frame in group.frames.items():
                write_json(root/f"{tag}-frozen-physical.json", frame.physical)
            for label, rays, seed in rows:
                cohort = root/label
                cohort.mkdir(exist_ok=resume)
                cfg = dict(native, rt=dict(native["rt"], samples_per_src=rays, seed=seed))
                cfg = validate(cfg)
                engine.config = cfg
                signature = fingerprint(cfg)
                for tag in TAGS:
                    frame = group.frames[tag]
                    path = cohort/tag
                    relative = path.relative_to(output).as_posix()
                    if relative in report["solves"]:
                        actual, _, _ = load_solve(path, report["solves"][relative])
                        if actual != cfg:
                            raise ValueError(f"Committed native configuration differs: {path}")
                        continue
                    check()
                    # Preserve stored inputs. Only restore ndarray behavior
                    # required by the existing Actor-local rigid transform.
                    physical = dict(frame.physical, actors=[dict(a, rotation_matrix=np.asarray(a["rotation_matrix"]),
                                                                position_m=np.asarray(a["position_m"]))
                                                           for a in frame.physical["actors"]])
                    physical = expand_parts(physical, vehicle, engine.actors)
                    physical["configuration_sha256"] = signature
                    if path.exists():
                        path.rename(cohort/f".orphan-{tag}-{uuid4().hex}")
                    stage = cohort/f".inflight-{tag}-{uuid4().hex}"
                    proof, h = solve(engine, physical, cfg, stage, True, check)
                    proof["relative_to_frozen_CSI"] = complex_errors(h, frame.channel)
                    stage.rename(path)
                    report["solves"][relative] = proof
                    write_json(output/"run.json", report)
                    print(group.selector, label, tag, f"{proof['solve_wall_s']:.3f}s", flush=True)
        report["status"] = "completed"
    except BaseException as exc:
        report.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if engine:
            engine.close()
        attempt.update(end_committed=len(report["solves"]), wall_s=perf_counter()-start, status=report["status"])
        report["total_native_wall_s"] = sum(row.get("wall_s", 0.) for row in report["attempts"])
        write_json(output/"run.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for mode in ("preflight", "archive", "run", "analyse"):
        sub = subs.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        if mode in ("preflight", "run"):
            sub.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
        if mode == "run":
            sub.add_argument("--max-seconds", type=int, required=True)
            sub.add_argument("--disk-mib", type=int, required=True)
            sub.add_argument("--allocator-mib", type=int, required=True)
            sub.add_argument("--extra-rays", type=int, nargs="*", default=[])
        if mode == "analyse":
            sub.add_argument("--from-run", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "run":
        if min(args.max_seconds,args.disk_mib,args.allocator_mib) < 1 or (
                any(n <= 500_000 for n in args.extra_rays) or len(set(args.extra_rays)) != len(args.extra_rays)):
            parser.error("Use positive caps and distinct optional budgets above 500000 rays")
        run_profiles(args)
        return
    if not args.out.resolve().is_relative_to(RUN_ROOT/"accelerated"/"physics-study"):
        parser.error("Put the new receipt under corpus-504/accelerated/physics-study")
    if args.mode == "preflight":
        report = dict(schema=SCHEMA, scope="CPU verification of frozen inputs only",
                      groups=[g.proof for g in frozen_groups(args.groups)],
                      solves=len(args.groups)*len(TAGS)*len(PROFILE_ROWS),
                      profiles=[dict(name=name,rays=rays,seed=seed) for name,rays,seed in PROFILE_ROWS])
    elif args.mode == "archive":
        report = archive_analysis()
    else:
        report = compare_run(args.from_run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
