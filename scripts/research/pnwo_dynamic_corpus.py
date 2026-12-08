"""Freeze geometry-only Town02 event sequences and collect 144 native Full64 states."""
import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import signal
from time import perf_counter

import numpy as np

import nwt_production as production
from nwt_corpus import Scenes
from nwt_group_store import fsync_dir, merge_fold, sha_file
from nwt_native_results import load_json
from nwt_transport_study import SceneSupport
from pnwo_v2_geometry import frames, stationary
from wiwo_ma.mechanics import euler_to_matrix
from wiwo_ma.neural_sim_v2.town import TownWorld
from wiwo_ma.neural_sim_v3.native import write_json
from wiwo_ma.platform.config import ROOT, validate
from wiwo_ma.platform.physics import PhysicalWorld, constrained_target

ASSETS = production.BASE / "town-assets"
DEFAULT_ROOT = production.P / "dynamic-144"
TRACKS = ROOT / "assets/town02/car_coordinate"
SCHEMA = "pnwo-town02-dynamic-144-v1"
MEMBERS = ("control", "joint", "opposite")
ROUTE_FOLDS = (
    ("train", "Straight 1", "OneCar", "car1.csv"),
    ("train", "Straight 2", "OneCar", "car1.csv"),
    ("train", "Corner 1", "OneCar", "car1.csv"),
    ("train", "Corner 2", "OneCar", "car1.csv"),
    ("validation", "Straight 3", "OneCar", "car1.csv"),
    ("validation", "Straight 3", "ThreeCar", "car3.csv"),
    ("test", "Corner 3", "OneCar", "car1.csv"),
    ("test", "Corner 3", "ThreeCar", "car3.csv"),
)
PROBE_PORT = 60
LEAD_TICKS = 40


def route_priority(index, candidates):
    """Avoid choosing the same road position for two trajectories of one family."""
    if not candidates:
        return []
    if index in (4, 6):
        fraction = .28
    elif index in (5, 7):
        fraction = .73
    else:
        fraction = .50
    return sorted(candidates, key=lambda tick: abs(tick - fraction * max(candidates)))


def pose(track, tick):
    p, angles, _, _ = track.pose(tick / 100)
    return dict(position_m=p, rotation_matrix=euler_to_matrix(angles))


def timed_events(ticks, blocked, reflected, center):
    """Require a bracketed shadow and an independently verified Actor specular birth."""
    left = center
    right = center
    while left > 0 and blocked[left - 1]:
        left -= 1
    while right + 1 < len(ticks) and blocked[right + 1]:
        right += 1
    if not blocked[center] or left < 2 or right >= len(ticks) - 2 or left == right:
        return None
    clear = np.flatnonzero(~blocked[:left - 1])
    if not len(clear):
        return None
    events = {int(clear[0]): "clear", left - 1: "pre_entry",
              (left + right) // 2: "deep_block", right: "pre_exit", right + 1: "recovered"}
    births = np.flatnonzero(reflected[1:] & ~reflected[:-1]) + 1
    # Keep a measured no-reflection state before the birth, even on another link.
    for birth in births:
        between = [i for i in events if i < birth]
        if birth in events or not between or reflected[max(between)]:
            continue
        return [(int(ticks[i]), event, bool(blocked[i]), bool(reflected[i]))
                for i, event in sorted((events | {int(birth): "specular_birth"}).items())]
    return None


class EventGeometry:
    def __init__(self, scenes):
        self.static = SceneSupport(scenes.base).static
        self.vehicle = scenes.vehicle
        triangles = np.concatenate([v[f] for v, f, _ in self.vehicle.parts])
        normal, area = frames(triangles)
        self.triangles = triangles[area > 1e-12]
        self.normal = normal[area > 1e-12]

    def reflected(self, tx, rx, actor):
        p, r = actor["position_m"], actor["rotation_matrix"]
        local_tx, local_rx = (tx - p) @ r, (rx - p) @ r
        chain, valid = stationary(local_tx, local_rx, self.triangles[:, None], self.normal[:, None])
        chain = chain[valid] @ r.T + p
        if not len(chain):
            return False
        start, via, end = np.moveaxis(chain, 1, 0)
        # Open the intersections at the selected surface. Each other face can still occlude.
        first = via + 1e-5 * (start - via)
        last = via + 1e-5 * (end - via)
        return bool(np.any(~(
            self.static.blocked(start, first) | self.static.blocked(last, end)
            | self.vehicle.blocked(start, first, actor) | self.vehicle.blocked(last, end, actor)
        )))

    def witness(self, track, index):
        finish = int(track.timestamps[-1] * 100) // 10 * 10
        candidates = list(range(200, finish - 150, 16))
        for center in route_priority(index, candidates):
            t = center / 100
            p, angles, _, _ = track.pose(t)
            rotation = euler_to_matrix(angles)
            tangent, lateral = rotation[:, 0], rotation[:, 1]
            lift = np.array([0., 0., .22])
            if not self.static.blocked((p - [0, 0, .8])[None], (p + [0, 0, .3])[None])[0]:
                continue
            ticks = np.arange(center - 115, center + 116, 5)
            actors = [pose(track, int(tick)) for tick in ticks]
            for side in (1, -1):
                tx, rx = p + side * 3.7 * lateral + lift, p - side * 3.7 * lateral + lift
                if self.static.blocked(tx[None], rx[None])[0]:
                    continue
                blocked = np.array([self.vehicle.blocked(tx[None], rx[None], actor)[0] for actor in actors])
                if not blocked[len(ticks) // 2] or blocked[0] or blocked[-1]:
                    continue
                for shift in (0., 2., -2., 4., -4.):
                    other = tx + side * .8 * lateral + (shift if shift else 1.) * tangent
                    if self.static.blocked(tx[None], other[None])[0]:
                        continue
                    reflected = np.array([self.reflected(tx, other, actor) for actor in actors])
                    events = timed_events(ticks, blocked, reflected, len(ticks) // 2)
                    if events:
                        return dict(tx_m=tx.tolist(), rx_m=rx.tolist(), reflection_rx_m=other.tolist(),
                                    anchor_tick=center, events=events)
        raise ValueError(f"No finite-geometry LOS and Actor reflection event for route {index}")


class DynamicScenes(Scenes):
    """Use identical endpoints at all six times and legal counterfactual branches at each."""
    def __init__(self, assets, scale):
        super().__init__(assets, scale)
        if scale != "full64":
            raise ValueError("Dynamic acquisition requires Full64")
        state = PhysicalWorld(self.base).state()
        self.offset = (np.asarray(state["tx_port_positions"])[PROBE_PORT]
                       - self.base["base_stations"][0]["position_m"])
        self.world = None
        self.route_id = None

    def configuration(self, item):
        cfg = deepcopy(self.base)
        track = self.track(item["route"], item["route_sha256"])
        self.vehicle.track = track
        duration = np.floor(track.timestamps[-1] * 10) / 10
        cfg["timing"]["duration_s"] = duration
        route = [dict(time_s=t, position_m=track.pose(t)[0].tolist(), orientation_deg=track.pose(t)[1])
                 for t in (0., duration)]
        cfg["actors"][0].update(position_m=route[0]["position_m"],
                                orientation_deg=route[0]["orientation_deg"], trajectory=route)
        site = item["witness"]
        cfg["base_stations"][0].update(position_m=(np.asarray(site["tx_m"]) - self.offset).tolist(), trajectory=[])
        for u in cfg["users"]:
            u["trajectory"] = []
        cfg["users"][0]["position_m"] = site["rx_m"]
        cfg["users"][1]["position_m"] = site["reflection_rx_m"]
        cfg["actions"] = []
        cfg["rt"]["max_display_paths"] = 0
        return validate(cfg)

    def group(self, item):
        cfg = self.configuration(item)
        start_tick = item["tick"] - LEAD_TICKS
        if (self.route_id != item["route_id"] or self.world is None
                or self.world.tick > start_tick or self.world.config != cfg):
            self.world = TownWorld(cfg, self.vehicle)
            self.route_id = item["route_id"]
        world = self.world
        t = item["tick"] / 100
        world.advance_to(start_tick / 100)
        snapshot = world.snapshot()
        bs = cfg["base_stations"][0]
        states = {}
        for arm, sign in zip(MEMBERS, (0, 1, -1), strict=True):
            started = perf_counter()
            world.restore(snapshot)
            targets = []
            if sign:
                indexes = (1, 6, 10, 15)
                for j, i in enumerate(indexes):
                    direction = sign * (-1) ** j
                    target = constrained_target(
                        cfg, bs["id"], bs["panels"][i]["id"],
                        [direction * item["translation_m"], 0., 0.],
                        [0., 0., direction * np.deg2rad(item["yaw_deg"])],
                    )
                    targets.append(target)
                world.submit_many(targets)
            state = world.advance_to(t)
            if not all(p["completed"] for p in state["mechanics"]):
                raise ValueError(f"Unsettled mechanical branch: {item['id']}/{arm}")
            states[arm] = (state, targets, perf_counter() - started)
        world.restore(snapshot)
        control = states["control"][0]
        if (len(control["tx_port_positions"]), len(control["rx_port_positions"])) != (64, 40):
            raise ValueError("Action changed Full64 port layout")
        # The production SDK receives float32 endpoints, including this witness port.
        np.testing.assert_allclose(control["tx_port_positions"][PROBE_PORT], item["witness"]["tx_m"], atol=4e-5, rtol=0)
        for name in MEMBERS[1:]:
            state = states[name][0]
            for key in ("rx_port_positions", "rx_port_orientations_rad", "rx_port_map"):
                np.testing.assert_array_equal(state[key], control[key])
            np.testing.assert_array_equal(state["actors"][0]["vertices"], control["actors"][0]["vertices"])
            if state["timestamp"] != control["timestamp"] or np.array_equal(state["tx_port_positions"], control["tx_port_positions"]):
                raise ValueError("Mechanics changed the common time or produced a zero-action arm")
        return cfg, states


def route_file(folder, family, member):
    return next((TRACKS / folder).glob(f"{family} (*/{member}"))


def source_hashes():
    return {str(p.relative_to(ROOT)): sha_file(p) for p in
            (Path(__file__).resolve(), Path(production.__file__).resolve(),
             ASSETS / "vehicle-receipt.json", ASSETS / "dynamic-config.json",
             production.P / "full64-verified.json", production.P / "cost-gpu-0/run.json")}


def freeze():
    scenes = DynamicScenes(ASSETS, "full64")
    geom = EventGeometry(scenes)
    tasks = []
    started = perf_counter()
    for index, (fold, family, archive, member) in enumerate(ROUTE_FOLDS):
        route = route_file(archive, family, member)
        path, digest = str(route.relative_to(ROOT)), sha_file(route)
        track = scenes.track(path, digest)
        witness = geom.witness(track, index)
        events = witness.pop("events")
        for step, (tick, label, block, reflect) in enumerate(events):
            item = dict(id=f"route-{index:02d}-frame-{step:02d}", split=fold, route_id=f"route-{index:02d}",
                        route_family=family, route=path, route_sha256=digest, step=step, tick=tick,
                        event=label, witness=witness, los_probe=dict(tx=PROBE_PORT, rx=0, blocked=block),
                        reflection_probe=dict(tx=PROBE_PORT, rx=1, visible_first_order_support=reflect),
                        translation_m=[.0005, .001, .002, .004][index % 4],
                        yaw_deg=[.05, .10, .20, .35][index % 4],
                        pair_members=list(MEMBERS), capture_policy="all")
            _, states = scenes.group(item)
            control = states["control"][0]
            tx = control["tx_port_positions"][[PROBE_PORT]]
            rx = control["rx_port_positions"]
            actor = control["actors"][0]
            if geom.static.blocked(tx, rx[[0]])[0] or bool(geom.vehicle.blocked(tx, rx[[0]], actor)[0]) != block:
                raise ValueError(f"Actual SDK endpoints change the LOS witness: {item['id']}")
            if geom.reflected(tx[0], rx[1], actor) != reflect:
                raise ValueError(f"Actual SDK endpoints change the reflection witness: {item['id']}")
            tasks.append(dict(scale="full64", item=item, path_states=3))
        print(f"Physical preflight {index + 1}/8: {fold} {family} {archive}/{member}, {[x[0] for x in events]}", flush=True)
    return dict(schema=SCHEMA, tasks=tasks, files=source_hashes(), mechanical_preflight_s=perf_counter()-started,
                native_reference="Fixed 100K, seed 42, 2.8 GHz, LOS + specular depth 3. Engineering label, not a converged reference.",
                leakage_scope="Whole trajectories and road families stay in one fold. Existing corpus is a separate experiment. Only train may build a propagation memory.")


def assign_routes(tasks, profile, gpus):
    by_route = {route: [] for route in sorted({t["item"]["route_id"] for t in tasks})}
    for t in tasks:
        by_route[t["item"]["route_id"]].append(t)
    lanes = {g: [] for g in gpus}
    for _, group in sorted(by_route.items(), key=lambda item: (-len(item[1]), item[0])):
        lane = min(lanes, key=lambda x: (len(lanes[x]), x))
        lanes[lane].extend(group)
    return lanes


def schedule(path):
    plan = load_json(path)
    digest = sha_file(path)
    if plan["schema"] != SCHEMA or not plan_sources_match(plan["files"], digest):
        raise ValueError("Plan provenance mismatch. Freeze in a new private run directory.")
    items = [t["item"] for t in plan["tasks"]]
    if (len(items) != 48 or len({i["id"] for i in items}) != 48
            or Counter(i["route_id"] for i in items) != dict.fromkeys((f"route-{j:02d}" for j in range(8)), 6)
            or Counter(i["split"] for i in items) != {"train": 24, "validation": 12, "test": 12}
            or len({i["route_sha256"] for i in items}) != 8
            or any(i["pair_members"] != list(MEMBERS) or i["capture_policy"] != "all" for i in items)):
        raise ValueError("Unexpected dynamic acquisition coverage")
    families = {}
    verified = {}
    for i in items:
        fold = families.setdefault(i["route_family"], i["split"])
        verified.setdefault(i["route"], i["route_sha256"])
        if fold != i["split"] or verified[i["route"]] != i["route_sha256"]:
            raise ValueError("Same road family crosses folds or inconsistent trajectory digest")
    for route, checksum in verified.items():
        if sha_file(ROOT / route) != checksum:
            raise ValueError(f"Original trajectory changed: {route}")
    return dict(tasks=[dict(t, plan_sha256=digest) for t in plan["tasks"]], plan_sha256=digest, profile={})


def plan_sources_match(frozen, plan_sha256):
    from hashlib import sha256

    current = source_hashes()
    if frozen == current:
        return True
    # The published 144-state plan predates the admission wiring. Its exact
    # bytes and physical planner are still required, along with every data hash.
    if plan_sha256 != "3b58a0afda9f538446e5df78cdf40700bac36684cbf81ba258d5fc6633308791":
        return False
    physical_planner = Path(__file__).read_bytes().split(b"\ndef schedule(", 1)[0]
    if sha256(physical_planner).hexdigest() != "76a065808e8458fc7af2a8da7540c687960ee6aca9607f1cd8ee070aac6291fa":
        return False
    # Current runner and scheduler bytes are bound separately to the new CUDA
    # smoke for each assignment. This compatibility case is only for this plan.
    current.update({
        "scripts/research/pnwo_dynamic_corpus.py": "2e0b1c10d99da3a88521965600d90303b8af3a4394c6b19f76748a9e7b2f3f35",
        "scripts/research/nwt_production.py": "a399804f454379d13e2f76aba9e4e788a33dee1061d45239518b15308f5b3876",
    })
    return frozen == current


def merge(root, data, disk_mib):
    pending, done = production.available_tasks(root, data)
    if pending or sum(x["path_labeled_states"] for x in done) != 144:
        raise ValueError("Merge requires 144 committed and path-labelled Full64 states")
    output = root / "merged"
    receipts = {}
    budget = disk_mib * 2**20
    for fold in ("train", "validation", "test"):
        tasks = [t for t in data["tasks"] if t["item"]["split"] == fold]
        destination = output / "full64" / fold
        if not destination.exists() and production.current_bytes(root) + sum(
            (production.published(root, t) / "native.h5").stat().st_size for t in tasks
        ) > budget:
            raise RuntimeError("Merging would exceed disk cap")
        receipts[fold] = merge_fold(root, destination, tasks)
    out = dict(plan_sha256=data["plan_sha256"], states=144, groups=48,
               path_states=144, folds=receipts, total_bytes=production.current_bytes(root))
    write_json(output / "manifest.json", out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    for name in ("prepare", "smoke", "run", "verify", "merge"):
        sub = cmd.add_parser(name)
        sub.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        if name == "smoke":
            sub.add_argument("--gpu", type=int, choices=range(4), required=True)
            sub.add_argument("--max-seconds", type=int, default=180)
        if name == "run":
            sub.add_argument("--smoke", type=Path)
            sub.add_argument("--gpus", type=int, nargs="+", required=True)
            sub.add_argument("--wall-seconds", type=int, required=True)
            sub.add_argument("--allocator-mib", type=int, required=True)
            sub.add_argument("--attempts", type=int, default=2)
        if name in ("run", "merge"):
            sub.add_argument("--disk-mib", type=int, required=True)
    worker = cmd.add_parser("worker")
    worker.add_argument("--assignment", type=Path, required=True)
    a = p.parse_args()
    if a.command == "worker":
        from nwt_acquisition_admission import verify_lane_admission

        def stop(*_):
            raise InterruptedError("Dynamic native acquisition stopped")
        signal.signal(signal.SIGTERM, stop)
        execution = load_json(a.assignment)
        if execution["runner_sha256"] != sha_file(Path(__file__).resolve()):
            raise ValueError("Runner changed after allocation")
        if execution["writer_sha256"] != sha_file(Path(__file__).with_name("nwt_group_store.py")):
            raise ValueError("Writer changed after allocation")
        root = Path(execution["root"])
        data = schedule(root / "plan.json")
        if any(t not in data["tasks"] for t in execution["tasks"]):
            raise ValueError("Unfrozen assignment")
        verify_lane_admission(root, execution, data["plan_sha256"], Path(__file__))
        production.native_worker(a, scene_factory=DynamicScenes)
        return 0
    root = a.root.resolve()
    if root == production.P or not root.is_relative_to(production.P) or root.is_relative_to(production.RUN_ROOT):
        p.error("Use a private production-01 directory outside the existing 504-state corpus")
    if a.command == "prepare":
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not (root / "plan.json").exists():
                write_json(root / "plan.json", freeze())
                fsync_dir(root)
    data = schedule(root / "plan.json")
    if a.command == "smoke":
        from nwt_acquisition_admission import ensure_smoke

        if not 1 <= a.max_seconds <= 3600:
            p.error("Smoke wall cap must be between 1 and 3600 seconds")
        with (root / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            binding = ensure_smoke(root, a.gpu, a.max_seconds)
        print(json.dumps(binding, indent=2))
        return 0
    if a.command == "run":
        from nwt_acquisition_admission import SMOKE_POINTER

        if not 0 < a.allocator_mib <= 32768:
            p.error("The allocator limit must be between 1 and 32768 MiB")
        smoke = a.smoke
        if smoke is None:
            pointer = root / SMOKE_POINTER
            if not pointer.is_file():
                p.error("Run the CUDA smoke subcommand first or provide a current receipt via --smoke")
            smoke = Path(load_json(pointer)["directory"])
        return production.run(a, data, root, assignment=assign_routes, worker_script=Path(__file__), smoke=smoke)
    if a.command == "merge":
        with (root / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            out = merge(root, data, a.disk_mib)
        print(json.dumps({k: v for k, v in out.items() if k != "folds"}, indent=2))
    if a.command == "verify":
        pending, done = production.available_tasks(root, data, deep=True)
        print(json.dumps(dict(states=sum(r["states"] for r in done), groups=len(done),
                              path_states=sum(r["path_labeled_states"] for r in done),
                              pending_groups=len(pending)), indent=2))
        return 2 if pending else 0
    if a.command == "prepare":
        print(f"{len(data['tasks'])} frozen groups, SHA256 {data['plan_sha256']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
