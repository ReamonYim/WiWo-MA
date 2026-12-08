"""Test pose-local finite specular discovery and Actor path births at Full64."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_pipeline import atomic_json
from nwt_native_results import load_json
from nwt_production import BASE
from pnwo_high_order import FirstHit, Mesh, prepare
from pnwo_local_modes import LocalModes
from pnwo_spatial_transport import exact
from wiwo_ma.mechanics import euler_to_matrix
from wiwo_ma.neural_sim_v2.town import Vehicle


def support(packet):
    users, positions = map(int, packet["dims"])
    inverse = {int(pose): index for index, pose in enumerate(packet["inverse"][0])}
    words = {}
    for order in range(4):
        p = f"o{order}_"
        if p + "link" not in packet:
            continue
        link = packet[p + "link"]
        triangles = packet.get(p + "surface_ids", np.empty((len(link), 0), int))
        actor = packet.get(p + "actor", np.zeros(len(link), bool))
        for k, word, moving in zip(link, triangles, actor, strict=True):
            rx, tx = divmod(int(k), positions)
            if rx >= users:
                raise ValueError("Invalid Full64 receiver")
            words[(rx, inverse[tx], order, *map(int, word))] = bool(moving)
    return words


def delta(q0, q1):
    fresh = q1.keys() - q0.keys()
    gone = q0.keys() - q1.keys()
    return dict(
        born=len(fresh),
        dead=len(gone),
        actor_born=sum(q1[k] for k in fresh),
        actor_dead=sum(q0[k] for k in gone),
        LOS_born=sum(k[2] == 0 for k in fresh),
        LOS_dead=sum(k[2] == 0 for k in gone),
    )


def nmse(h, target):
    return float(np.sum(abs(h - target) ** 2) / max(np.sum(abs(target) ** 2), 1e-30))


def continuous(a, mesh, saved, cfg, build):
    track = Vehicle(BASE / "town-assets/vehicle-receipt.json").track
    for s in saved:
        position, yaw, _, _ = track.pose(s["timestamp"])
        np.testing.assert_allclose(
            position, s["actors"][0]["position_m"], atol=1e-11, rtol=0
        )
        np.testing.assert_allclose(
            euler_to_matrix(yaw), s["actors"][0]["rotation_matrix"], atol=1e-11, rtol=0
        )
    discovery = LocalModes(mesh, compose=False)
    output, previous = [], None
    for i in range(6):
        time = (90 + i * 6) / 100.0
        pose = deepcopy(saved[0])
        position, yaw, velocity, omega = track.pose(time)
        pose["actors"][0].update(
            position_m=position.tolist(),
            rotation_matrix=euler_to_matrix(yaw).tolist(),
            velocity_m_s=velocity.tolist(),
            angular_velocity_rad_s=np.asarray(omega).tolist(),
        )
        start = perf_counter()
        packet, detail = prepare(
            mesh, cfg, [pose], a.rays, 5.0, actor_aims=192, discovery=discovery
        )
        h = exact(packet, (0, 1, 2, 3))
        wall = perf_counter() - start
        if h.shape != (1, 40, 64, 64):
            raise ValueError("Continuous experiment changed Full64 shape")
        modes = support(packet)
        output.append(
            dict(
                pose_time_s=time,
                total_s=wall,
                discovery=discovery.last,
                geometry_s=detail["geometry_s"],
                modes=len(modes),
                changes=delta(previous, modes) if previous is not None else None,
            )
        )
        previous = modes
        print("continuous_actor", time, wall, flush=True)
    atomic_json(
        a.out,
        dict(
            scope="Actor track replay, shared TX/RX, pose-local discovery and full 64-port finite field",
            mesh_build_s=build,
            frames=output,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first-hit", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--rays", type=int, default=2048)
    p.add_argument("--continuous", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh dynamic experiment result")
    cost = BASE / "production-01/cost-gpu-0/full64"
    names = ("moving", "moving_with_joint_action")
    saved = [load_json(cost / tag / "physical-state.json") for tag in names]
    configs = [
        load_json(cost / tag / "complete_paths/native-config.json") for tag in names
    ]
    started = perf_counter()
    mesh = Mesh(configs[0], FirstHit(a.first_hit), "full64")
    build = perf_counter() - started
    if a.continuous:
        continuous(a, mesh, saved, configs[0], build)
        return
    frozen = deepcopy(saved[0])
    frozen["actors"] = saved[1]["actors"]
    modes = dict(
        fresh_full=None,
        static_cached=LocalModes(mesh, actor_probes=False, compose=False),
        local_probes=LocalModes(mesh, compose=False),
        local_composition=LocalModes(mesh),
    )
    result = dict(mesh_build_s=build, controlled={})
    rows = {}
    for name, discovery in modes.items():
        estimates, words, stages = [], [], []
        for pose in (saved[0], frozen):
            started = perf_counter()
            packet, report = prepare(
                mesh,
                configs[0],
                [pose],
                a.rays,
                5.0,
                actor_aims=192,
                discovery=discovery,
            )
            h = exact(packet, (0, 1, 2, 3))
            estimates.append(h)
            words.append(support(packet))
            stages.append(
                dict(
                    **report,
                    total_s=perf_counter() - started,
                    local=discovery.last if discovery else None,
                )
            )
        rows[name] = (estimates, words)
        result["controlled"][name] = dict(stages=stages, change=delta(*words))
        print(name, result["controlled"][name]["change"], flush=True)
    y, keys = rows["fresh_full"]
    need = keys[1].keys() - keys[0].keys()
    need_death = keys[0].keys() - keys[1].keys()
    for name, (h, words) in rows.items():
        picked = words[1].keys() - words[0].keys()
        dropped = words[0].keys() - words[1].keys()
        result["controlled"][name].update(
            matched_births=len(need & picked),
            matched_deaths=len(need_death & dropped),
            matched_actor_births=sum(keys[1][k] for k in need & picked),
            CSI_after_nmse_to_fresh=nmse(h[1], y[1]),
            delta_nmse_to_fresh=nmse(h[1] - h[0], y[1] - y[0]),
        )
    result["absolute_raw_cost_poses"] = {}
    for tag, state, config in zip(names, saved, configs, strict=True):
        with np.load(
            cost / tag / "complete_paths/channel.npz", allow_pickle=False
        ) as f:
            target = f["H"][:, 0][None, ...]
        here = {}
        for method in ("fresh_full", "local_composition"):
            start = perf_counter()
            packet, report = prepare(
                mesh,
                config,
                [state],
                a.rays,
                5.0,
                actor_aims=192,
                discovery=modes[method],
            )
            h = exact(packet, (0, 1, 2, 3))
            here[method] = dict(
                seconds=perf_counter() - start,
                CSI_NMSE=nmse(h, target),
                Actor_modes=sum(support(packet).values()),
                discovery_s=report["discovery_s"],
            )
        result["absolute_raw_cost_poses"][tag] = here
    result["scope"] = (
        "Controlled comparison uses identical archived TX/RX and two actual archived Actor poses. "
        "Fresh geometry is a deterministic teacher, raw CSI is separate and uses unchanged cost states."
    )
    atomic_json(a.out, result)


if __name__ == "__main__":
    main()
