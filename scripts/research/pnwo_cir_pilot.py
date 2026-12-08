"""Evaluate independently traced sparse native apertures on fixed Full64 actions."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

STUDY = Path("artifacts/neural_sim_v3/production-01/cir-continuous-operator-v3")


def path_fields(where, selected, control):
    from pnwo_anchor_data import classify

    rays = []
    presence = np.zeros((40, 64), dtype=bool)
    for table in sorted(where.glob("paths-*.npz")):
        with np.load(table, allow_pickle=False) as d:
            k, order = classify(d)
            tx = selected[d["tx_port"]].astype(np.int64)
            valid = (k > 1) & (abs(d["coefficient"]) > 1e-10)
            presence[d["user"][valid], tx[valid]] = True
            if control:
                keep = order > 0
                rays.append(
                    dict(
                        ray_tx=tx[keep],
                        ray_rx=d["user"][keep].astype(np.int64),
                        ray_kind=k[keep].astype(np.int64),
                        ray_coef=d["coefficient"][keep],
                        ray_delay=d["delay_s"][keep].astype(float),
                        ray_vertex=d["vertices"][keep, 0].astype(float),
                    )
                )
    if control:
        return {k: np.concatenate([x[k] for x in rays]) for k in rays[0]}, presence
    return presence


def sample(lane, encoder=None):
    from nwt_group_store import sha_file
    from pnwo_cir_capture import ASSETS, ARM_NAMES, read, ports
    from pnwo_cst_data import SceneEncoder
    from pnwo_dynamic_corpus import DynamicScenes

    run = read(lane / "run.json")
    assert len(run["captures"]) == 7
    assert run["group"]["split"] == "development"
    for tag, receipt in run["captures"].items():
        assert sha_file(lane / tag / "channel.npz") == receipt["CSI_sha256"]
        for filename, proof in receipt["paths"].items():
            assert sha_file(lane / tag / filename) == proof["sha256"]
    group = run["group"]
    states = [read(lane / f"physical-{arm}.json") for arm in ARM_NAMES]
    scene = DynamicScenes(ASSETS, "full64")
    cfg = scene.configuration(group)
    encoder = SceneEncoder(cfg) if encoder is None else encoder
    geometry, _, _ = encoder.encode(cfg, states, None)
    truth = []
    pose_support = []
    for arm in ARM_NAMES:
        folder = lane / f"{arm}-4"
        with np.load(folder / "channel.npz") as d:
            truth.append(d["H"][:, 0])
            offsets = d["frequency_offsets_hz"].astype(float)
        pose_support.append(path_fields(folder, ports(4), False))
    actor = states[0]["actors"][0]
    base = dict(
        **geometry,
        H=np.stack(truth),
        offsets=offsets,
        support=np.stack(pose_support),
        actor_pos=np.array(actor["position_m"]),
        actor_rot=np.array(actor["rotation_matrix"]),
        actor_size=np.array(actor["size_m"]),
    )
    for n in (1, 2, 4):
        folder = lane / f"control-{n}"
        with np.load(folder / "channel.npz") as d:
            measured = d["H"][:, 0]
        s = read(folder / "aperture.json")
        np.testing.assert_array_equal(s["original_port_indices"], ports(n))
        assert s["physically_traced_tx"] == len(ports(n)) == measured.shape[1]
        rays, _ = path_fields(folder, ports(n), True)
        yield n, dict(**base, **rays, measured=measured, budget=n)


def build(out):
    from pnwo_cir_capture import ASSETS, read
    from pnwo_cst_data import SceneEncoder
    from pnwo_dynamic_corpus import DynamicScenes

    out.mkdir(parents=True, exist_ok=False)
    encoder = None
    for lane in range(4):
        root = STUDY / f"native-lane-{lane}"
        group = read(root / "run.json")["group"]
        if encoder is None:
            scene = DynamicScenes(ASSETS, "full64")
            encoder = SceneEncoder(scene.configuration(group))
        for n, packet in sample(root, encoder):
            np.savez(out / f"lane{lane}-ports{n}.npz", **packet)
        print("pilot", lane, flush=True)


def compare(pack, run, out):
    import torch
    from pnwo_anchor_train import metrics, read, save
    from pnwo_cir_operator import BUDGETS, FEATURES, Operator

    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    nets = {k: Operator(k).to(device).eval() for k in ("tangent", "physical", "wave")}
    nets["wave"].load_state_dict(torch.load(run / "wave.pt", weights_only=True))
    data = {}
    stats = []
    with torch.inference_mode():
        for file in sorted(pack.glob("*.npz")):
            lane = int(file.stem[4])
            with np.load(file, allow_pickle=False) as f:
                d = {k: torch.as_tensor(f[k], device=device) for k in FEATURES}
                n = int(f["budget"])
                d["budget"] = n
                h = torch.as_tensor(f["H"], device=device)
            data[lane, n] = d, h
            count = STUDY / f"native-lane-{lane}" / "run.json"
            cost = read(count)["captures"][f"control-{n}"]["solve_wall_s"]
            choices = torch.tensor(
                [i for i in range(64) if i % 4 not in BUDGETS[n]], device=device
            )
            for k, net in nets.items():
                if k == "wave" and n != 2:
                    continue
                net(d)
                time = []
                for _ in range(5):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    pred, _ = net(d)
                    torch.cuda.synchronize()
                    time.append(perf_counter() - start)
                stats.append(
                    dict(
                        lane=lane,
                        ports=n,
                        method=k,
                        anchor_cost_s=cost,
                        operator_s=float(np.median(time)),
                        **metrics(pred, h, choices),
                    )
                )
        history = []
        # Three pilot conditions use one route. Compare refreshed vs previous CIR.
        for old, new in ((0, 1), (0, 2), (1, 2)):
            for n in (1, 2, 4):
                d0, _ = data[old, n]
                d1, h = data[new, n]
                mix = dict(d0)
                for k in ("tx", "query", "carrier_factor", "direct", "delay_s"):
                    mix[k] = torch.cat((d0[k][:1], d1[k]), dim=0)
                for k in ("actor_pos", "actor_rot", "actor_size", "scene", "env"):
                    mix[k] = d1[k]
                # Preserve the measured-boundary condition for the source time
                # only. At later times even identical devices can see a new field.
                physical = nets["physical"]
                p, _ = physical(mix, freeze_matching=False)
                keep = torch.tensor(
                    [i for i in range(64) if i % 4 not in BUDGETS[n]], device=device
                )
                history.append(
                    dict(old_lane=old, new_lane=new, ports=n, **metrics(p[1:], h, keep))
                )
    save(
        out,
        dict(
            rows=stats,
            history=history,
            scope="New development routes; no blind captures.",
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("build", "compare"))
    p.add_argument("--pack", type=Path, default=STUDY / "pilot-pack")
    p.add_argument("--run", type=Path)
    p.add_argument("--out", type=Path, default=STUDY / "pilot-result.json")
    a = p.parse_args()
    if a.command == "build":
        build(a.pack)
    else:
        if a.out.exists():
            raise FileExistsError(a.out)
        compare(a.pack, a.run, a.out)
