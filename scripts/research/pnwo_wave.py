"""Finite-patch, complex-polarized wave injection and learned local scattering."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

from nwt_tensor import receive, send


C = 299792458.0
EPS0 = 8.8541878188e-12


def unit(x):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-14)


def antenna(rot, direction, tr38901, slant=0.0):
    """Match the platform's ZYX-rotated Cartesian 38.901 model-2 field."""
    local = (rot.transpose(-2, -1) @ direction[..., None])[..., 0]
    theta = local[..., 2].clamp(-1, 1).acos()
    phi = torch.atan2(local[..., 1], local[..., 0])
    el = torch.stack(
        (theta.cos() * phi.cos(), theta.cos() * phi.sin(), -theta.sin()), dim=-1
    )
    az = torch.stack((-phi.sin(), phi.cos(), torch.zeros_like(phi)), dim=-1)
    vec = (rot @ (np.cos(slant) * el + np.sin(slant) * az)[..., None])[..., 0]
    if tr38901:
        width = np.deg2rad(65.0)
        d = (
            (12 * ((theta - np.pi / 2) / width).square()).clamp_max(30)
            + (12 * (phi / width).square()).clamp_max(30)
        ).clamp_max(30)
        vec = vec * torch.pow(10.0, (8 - d) / 20)[..., None]
    return vec


def angular(frame, direction, modes):
    """Two transverse polarizations in 1–3 signed local angular basis modes."""
    tangent = frame[..., :, :2].transpose(-2, -1)
    projection = (tangent * direction[..., None, :]).sum(-1)
    transverse = tangent - projection[..., None] * direction[..., None, :]
    # Both the incoming and outgoing basis take the outward ray direction.
    # Cosine weights form a projected aperture with zero back illumination.
    cosine = (frame[..., 2] * direction).sum(-1).clamp(0.0, 1.0)
    f = torch.cat(
        (torch.ones_like(cosine)[..., None], np.sqrt(3) * projection), dim=-1
    )[..., :modes]
    value = (
        cosine.sqrt()[..., None, None, None]
        * f[..., None, None]
        * transverse[..., None, :, :]
    )
    return value.flatten(-3, -2)


def radial(distance, frequency, mask, phase):
    # Radiative Green kernel, with a radiative-only minimum between supports.
    safe = distance.clamp_min(1e-9)
    phase_term = (
        torch.exp(-2j * np.pi * frequency[:, None] / C * safe.reshape(1, -1))
        if phase
        else torch.ones_like(frequency)[:, None]
    )
    return (
        (phase_term * mask.reshape(1, -1) / (4 * np.pi * safe.reshape(1, -1)))
        .to(torch.complex128)
        .reshape(len(frequency), *distance.shape)
    )


def slab(material, carrier):
    er, conductivity, thickness, scatter = material.T
    cos = 2**-0.5
    eps = er - 1j * conductivity / (2 * np.pi * carrier * EPS0)
    q = (eps - (1 - cos * cos)).sqrt()
    propagation = (-4j * np.pi * carrier * thickness * q / C).exp()
    te = (cos - q) / (cos + q)
    tm = (eps * cos - q) / (eps * cos + q)
    s = (1 - scatter.square()).clamp_min(0.0).sqrt()
    return torch.stack(
        (
            tm * (1 - propagation) / (1 - tm.square() * propagation) * s,
            te * (1 - propagation) / (1 - te.square() * propagation) * s,
        ),
        dim=-1,
    )


def data_from(file, device):
    with np.load(file, allow_pickle=False) as f:
        return {
            k: torch.as_tensor(
                f[k],
                device=device,
                dtype=(
                    torch.complex128
                    if k == "h"
                    else torch.bool
                    if f[k].dtype.kind == "b"
                    else torch.float64
                ),
            )
            for k in f.files
        }


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Environment:
    """Action-independent mesh propagation and receive maps, kept on the device."""

    def __init__(self, data, modes, carrier, *, phase=True, actor=True, rx_slant=0.0):
        self.d = data
        self.frequency = data["frequency"]
        self.phase = phase
        self.modes = modes
        self.rx_slant = rx_slant
        p, frame, rx = data["p"], data["frame"], data["rx"]
        self.n = len(p)
        self.channels = modes * 2
        self.rx_count = len(rx)
        self.carrier = carrier
        active = (
            ~data["actor_nodes"] if not actor else torch.ones_like(data["actor_nodes"])
        )
        actor_mask = active[:, None] & active[None, :]
        d = p[:, None] - p[None, :]
        sep = torch.linalg.vector_norm(d, dim=-1)
        ray = unit(d)
        recv = angular(frame[:, None], -ray, modes)
        emit = angular(frame[None, :], ray, modes)
        projection = torch.einsum("ijax,ijbx->ijab", recv, emit)
        kernel = radial(
            sep,
            self.frequency,
            data["edge"] & actor_mask & (sep > 4 * C / carrier),
            phase,
        )
        edge = (kernel[..., None, None] * projection).permute(0, 1, 3, 2, 4)
        self.g = edge.reshape(
            len(self.frequency), self.n * self.channels, self.n * self.channels
        )
        rv = rx[None, :, :] - p[:, None]
        direction = unit(rv)
        receive = antenna(data["rx_rot"][None], -direction, False, rx_slant)
        outgoing = (angular(frame[:, None], direction, modes) @ receive[..., None])[
            ..., 0
        ]
        dist = torch.linalg.vector_norm(rv, dim=-1)
        rz = radial(dist, self.frequency, data["rmask"] & active[:, None], phase)
        # Convert the accumulated radiative field to the native matched
        # antenna voltage convention, exactly once at reception.
        self.R = (
            (rz[..., None] * outgoing * C / carrier)
            .permute(0, 2, 1, 3)
            .reshape(len(self.frequency), self.rx_count, -1)
        )
        materials = data["material"]
        te_tm = slab(materials, carrier)
        self.slab_diag = torch.diag_embed(te_tm.repeat(1, modes))
        self.area_factor = (
            2j * np.pi * self.frequency[:, None] / C * data["area"][None, :] * active
        )
        shift = (p - p.mean(0)) / 40
        self.local_features = torch.cat(
            (
                torch.log1p(materials[:, :2]),
                materials[:, 2:] * 10,
                frame[..., 2],
                shift,
                data["actor_nodes"][:, None],
            ),
            dim=1,
        )
        self.active = active

    def inject(self, lo, hi, tx_slant=0.0):
        """Propagate the actual element position, direction and pattern to patches."""
        d = self.d
        tx = d["tx"][lo:hi]
        rot = d["tx_rot"][lo:hi]
        rv = d["p"][None, :, None] - tx[:, None]
        direction = unit(rv)
        emit = antenna(rot[:, None], direction, True, tx_slant)
        incoming = (
            angular(d["frame"][None, :, None], -direction, self.modes) @ emit[..., None]
        )[..., 0]
        r = torch.linalg.vector_norm(rv, dim=-1)
        t = radial(
            r,
            self.frequency,
            d["tmask"][lo:hi] & self.active[None, :, None],
            self.phase,
        )
        injection = (
            (t[..., None] * incoming)
            .permute(0, 2, 4, 1, 3)
            .reshape(len(self.frequency), self.n * self.channels, -1)
        )
        direct = d["rx"][None, :, None] - tx[:, None]
        ray = unit(direct)
        coupling = (
            antenna(rot[:, None], ray, True, tx_slant)
            * antenna(d["rx_rot"][None, :, None], -ray, False, self.rx_slant)
        ).sum(-1)
        free = radial(
            torch.linalg.vector_norm(direct, dim=-1),
            self.frequency,
            d["los"][lo:hi],
            self.phase,
        )
        los = (free * coupling * C / self.carrier).permute(1, 2, 3, 0)
        return injection, los


class Scattering(nn.Module):
    """One reciprocal, bounded complex correction per local angular block."""

    def __init__(self, modes, width=48):
        super().__init__()
        self.channels = modes * 2
        self.net = nn.Sequential(
            nn.Linear(11, width, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(width, width, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(width, 2 * self.channels**2, dtype=torch.float64),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, environment, coupling=True):
        shape = (-1, self.channels, self.channels, 2)
        d = torch.view_as_complex(
            self.net(environment.local_features).reshape(shape).tanh() / self.channels
        )
        # Reciprocity is in the chosen angular port convention; this bound
        # regularizes matrix gains without claiming global passivity.
        d = (d + d.transpose(-1, -2)) / 2
        if not coupling:
            d = torch.diag_embed(d.diagonal(dim1=-2, dim2=-1))
        return environment.slab_diag + d


def scatter_field(block, value):
    return (block @ value.reshape(*block.shape[:2], block.shape[-1], -1)).reshape_as(
        value
    )


def render(env, source, los, network=None, order=3, coupling=True):
    if not order:
        return los
    kernel = network(env, coupling) if network is not None else env.slab_diag
    local = env.area_factor[..., None, None] * kernel
    current = scatter_field(local, source)
    total = current
    for _ in range(1, order):
        current = scatter_field(local, env.g @ current)
        total = total + current
    batch, rx, tx, freq = los.shape
    radiated = (env.R @ total).reshape(freq, rx, batch, tx).permute(2, 1, 3, 0)
    return los + radiated


def objective(pred, target):
    absolute = (
        (pred - target).abs().square().flatten(1).sum(1)
        / target.abs().square().flatten(1).sum(1).clamp_min(1e-30)
    ).mean()
    delta = target[1:] - target[:1]
    rel = delta.abs().square().flatten(1).sum(1)
    diff = (pred[1:] - pred[:1] - delta).abs().square().flatten(1).sum(1)
    # A declared numerical guard prevents one tiny denominator dominating.
    paired = (
        diff / (rel + 1e-10 * target[0].abs().square().sum()).clamp_min(1e-30)
    ).mean()
    return absolute, paired


def log(stage, **payload):
    print(json.dumps(dict(stage=stage, **payload), allow_nan=False), flush=True)


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepared(data, carrier, modes):
    env = Environment(data, modes, carrier)
    source, los = env.inject(0, len(data["tx"]))
    return env, source, los, data["h"]


def predict_modes(env, source, los, model):
    return {
        **{
            f"physical_{order}": render(env, source, los, order=order)
            for order in range(4)
        },
        "neural_3": render(env, source, los, model),
        "neural_1": render(env, source, los, model, order=1),
        "neural_diagonal": render(env, source, los, model, coupling=False),
    }


def fit(args, meta, device):
    args.out.mkdir(parents=True, exist_ok=False)
    t = perf_counter()
    dataset = {}
    for split in ("train", "validation"):
        dataset[split] = {
            x["group"]: prepared(
                data_from(args.geometry / split / f"{x['group']}.npz", device),
                meta["carrier"],
                args.modes,
            )
            for x in meta["groups"][split]
        }
    sync(device)
    preprocessing = perf_counter() - t
    torch.manual_seed(args.seed)
    model = Scattering(args.modes, args.width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    rng = np.random.default_rng(args.seed)
    train = list(dataset["train"].values())
    val = list(dataset["validation"].values())
    history = []
    best = float("inf")
    fit_start = perf_counter()
    for epoch in range(args.epochs):
        e = perf_counter()
        training = []
        for i in rng.permutation(len(train)):
            env, t, l, h = train[i]
            optimizer.zero_grad(set_to_none=True)
            a, b = objective(render(env, t, l, model), h)
            (a + 0.5 * b).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            training.append((a.item(), b.item()))
        with torch.inference_mode():
            values = np.asarray(
                [
                    [x.item() for x in objective(render(e, t, l, model), h)]
                    for e, t, l, h in val
                ]
            )
        row = dict(
            epoch=epoch + 1,
            train=np.mean(training, axis=0).tolist(),
            validation=values.mean(0).tolist(),
            wall_s=perf_counter() - e,
        )
        history.append(row)
        log("pnwo_epoch", **row)
        selection = float(values.mean(0) @ [1.0, 0.5])
        if selection < best:
            best = selection
            best_epoch = epoch + 1
            best_params = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
    model.load_state_dict(best_params)
    parameters = sum(p.numel() for p in model.parameters())
    fit_wall = perf_counter() - fit_start
    torch.save(
        dict(
            state=best_params,
            modes=args.modes,
            width=args.width,
            seed=args.seed,
            best_epoch=best_epoch,
        ),
        args.out / "checkpoint.pt",
    )
    with torch.inference_mode():
        for split, rows in dataset.items():
            dest = args.out / split
            dest.mkdir()
            for name, (env, t, l, h) in rows.items():
                prediction = predict_modes(env, t, l, model)
                if split == "validation":
                    actor = Environment(env.d, env.modes, env.carrier, actor=False)
                    aa, _ = actor.inject(0, len(env.d["tx"]))
                    # Retain the same analytic direct-visibility term to isolate
                    # actor scattering instead of changing LOS obstruction.
                    prediction["neural_no_actor_scatter"] = render(actor, aa, l, model)
                    no_phase = Environment(env.d, env.modes, env.carrier, phase=False)
                    aa, bb = no_phase.inject(0, len(env.d["tx"]))
                    prediction["neural_no_phase"] = render(no_phase, aa, bb, model)
                np.savez_compressed(
                    dest / f"{name}.npz",
                    h=h.cpu().numpy(),
                    **{k: v.cpu().numpy() for k, v in prediction.items()},
                )
    report = dict(
        device=str(device),
        modes=args.modes,
        width=args.width,
        seed=args.seed,
        parameters=parameters,
        preprocessing_s=preprocessing,
        fit_wall_s=fit_wall,
        best_epoch=best_epoch,
        history=history,
        GPU=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    (args.out / "fit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def benchmark(args, meta, device):
    data_dir = args.geometry / "benchmark"
    model, modes = load_model(args.fit / "checkpoint.pt", device)
    report = {}
    with torch.inference_mode():
        for row in meta["groups"]["benchmark"]:
            count = len(row["tags"])
            load = perf_counter()
            data = data_from(data_dir / f"{row['group']}.npz", device)
            sync(device)
            transfer = perf_counter() - load
            t = perf_counter()
            env = Environment(data, modes, meta["carrier"])
            sync(device)
            compile_s = perf_counter() - t
            query = []
            for _ in range(3):
                t = perf_counter()
                for lo in range(0, count, args.chunk):
                    source, direct = env.inject(lo, min(lo + args.chunk, count))
                    output = render(env, source, direct, model)
                    if not torch.isfinite(output).all():
                        raise ValueError("Nonfinite legal-action channel")
                sync(device)
                query.append(perf_counter() - t)
            item = dict(
                count=count,
                mechanics_s=row["mechanics_s"],
                visibility_preparation_s=row["geometry_s"],
                shared_history_s=row["shared_history_s"],
                data_load_and_transfer_s=transfer,
                environment_compile_s=compile_s,
                batch_render_s=float(np.median(query)),
            )
            item["serial_step_components_s"] = sum(
                item[k]
                for k in (
                    "mechanics_s",
                    "visibility_preparation_s",
                    "environment_compile_s",
                    "data_load_and_transfer_s",
                    "batch_render_s",
                )
            )
            item["actions_per_s"] = count / item["serial_step_components_s"]
            item["peak_GPU_allocated_bytes"] = (
                torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None
            )
            report[str(count)] = item
            log("pnwo_benchmark", **item)
    write_report(
        args.out,
        dict(
            device=str(device),
            GPU=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            batches=report,
            full_build_s=meta["static_build_s"],
            native_fallback_enabled=False,
            fallback_rate="unmeasured; no stability gate installed",
        ),
    )


def load_model(checkpoint, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = Scattering(saved["modes"], saved.get("width", 48)).to(device).eval()
    model.load_state_dict(saved["state"])
    return model, saved["modes"]


def serve(args, device):
    model, modes = load_model(args.fit / "checkpoint.pt", device)
    env = None
    token = None
    with torch.inference_mode():
        while (raw := receive(sys.stdin.buffer)) is not None:
            if "quit" in raw:
                return
            started = perf_counter()
            identity = raw.pop("environment").item()
            carrier = float(raw.pop("carrier"))
            data = {
                k: torch.as_tensor(
                    value,
                    device=device,
                    dtype=torch.bool if value.dtype.kind == "b" else torch.float64,
                )
                for k, value in raw.items()
            }
            sync(device)
            device_input = perf_counter() - started
            started = perf_counter()
            if env is None or token != identity:
                env = Environment(data, modes, carrier)
                token = identity
            else:
                env.d = {**env.d, **data}
            frame = perf_counter() - started
            started = perf_counter()
            outputs = []
            for i in range(0, len(data["tx"]), args.chunk):
                injected, los = env.inject(i, min(i + args.chunk, len(data["tx"])))
                outputs.append(render(env, injected, los, model))
            combined = torch.cat(outputs)
            sync(device)
            render_s = perf_counter() - started
            t = perf_counter()
            h = combined.cpu().numpy()
            sync(device)
            reply = dict(
                H=h,
                input_s=np.array(device_input),
                environment_s=np.array(frame),
                render_s=np.array(render_s),
                output_s=np.array(perf_counter() - t),
                peak_bytes=np.array(
                    torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else 0
                ),
                reserved_bytes=np.array(
                    torch.cuda.max_memory_reserved(device)
                    if device.type == "cuda"
                    else 0
                ),
                GPU=np.array(
                    torch.cuda.get_device_name(device) if device.type == "cuda" else ""
                ),
            )
            send(sys.stdout.buffer, reply)


def verify(args, meta, device):
    model, modes = load_model(args.fit / "checkpoint.pt", device)
    entry = meta["groups"]["validation"][0]
    file = args.geometry / "validation" / f"{entry['group']}.npz"
    d = data_from(file, device)
    env = Environment(d, modes, meta["carrier"])
    with torch.inference_mode():
        source, los = env.inject(0, len(d["tx"]))
        whole = render(env, source, los, model)
        separated = torch.cat(
            [render(env, *env.inject(i, i + 1), model) for i in range(len(d["tx"]))]
        )
        # Form one group containing only action-minus-control source columns.
        native_shape = (
            len(env.frequency),
            env.n * env.channels,
            len(d["tx"]),
            d["tx"].shape[1],
        )
        t = source.reshape(native_shape)
        delta = (t[:, :, 1:] - t[:, :, :1]).reshape(*source.shape[:2], -1)
        coupled = render(env, delta, los[1:] - los[:1], model)
        torch.testing.assert_close(whole, separated, atol=2e-13, rtol=1e-10)
        torch.testing.assert_close(
            whole[1:] - whole[:1], coupled, atol=2e-13, rtol=1e-10
        )
        zero = Scattering(modes).to(device)
        torch.testing.assert_close(
            render(env, source, los, zero), render(env, source, los), atol=0, rtol=0
        )
        index = 0
        # Explicit scalar-block reference for each interaction order. This
        # verifies the algebra, alongside the separate native-supported solver.
        value = source[index].clone()
        s = env.area_factor[index, :, None, None] * model(env)
        graph = env.g[index].reshape(env.n, env.channels, env.n, env.channels)
        total = torch.zeros_like(value)
        for order in range(3):
            inc = value.reshape(env.n, env.channels, -1)
            if order:
                inc = torch.stack(
                    [
                        sum(graph[i, :, j] @ inc[j] for j in range(env.n))
                        for i in range(env.n)
                    ]
                )
            value = torch.stack([s[i] @ inc[i] for i in range(env.n)]).reshape_as(value)
            total += value
        reference = (env.R[index] @ total).reshape(
            env.rx_count, len(d["tx"]), d["tx"].shape[1]
        ).transpose(0, 1) + los[..., index]
        torch.testing.assert_close(reference, whole[..., index], atol=2e-13, rtol=1e-10)
        hz, v = env.inject(0, 1, tx_slant=np.pi / 2)
        cross_polar = render(env, hz, v, model)
        report = dict(
            device=str(device),
            group=entry["group"],
            shared_vs_single_max_abs=float((whole - separated).abs().max()),
            direct_delta_max_abs=float((whole[1:] - whole[:1] - coupled).abs().max()),
            explicit_order_at_one_tone_max_abs=float(
                (reference - whole[..., index]).abs().max()
            ),
            physical_initialization_identical=True,
            horizontal_injection_finite=bool(torch.isfinite(cross_polar).all()),
            distinct_horizontal_field_max_abs=float(
                (cross_polar - whole[:1]).abs().max()
            ),
            visible_edges=int(env.d["edge"].sum()),
            size=list(whole.shape),
        )
        if device.type == "cuda":
            cpu = torch.device("cpu")
            cpu_model, _ = load_model(args.fit / "checkpoint.pt", cpu)
            cpu_env = Environment(data_from(file, cpu), modes, meta["carrier"])
            cpu_output = render(cpu_env, *cpu_env.inject(0, len(d["tx"])), cpu_model)
            gpu_output = whole.cpu()
            torch.testing.assert_close(gpu_output, cpu_output, atol=2e-13, rtol=1e-10)
            torch.testing.assert_close(
                gpu_output[1:] - gpu_output[:1],
                cpu_output[1:] - cpu_output[:1],
                atol=2e-13,
                rtol=1e-10,
            )
            report.update(
                CPU_vs_CUDA_max_abs=float((gpu_output - cpu_output).abs().max()),
                CPU_vs_CUDA_delta_max_abs=float(
                    (
                        (gpu_output[1:] - gpu_output[:1])
                        - (cpu_output[1:] - cpu_output[:1])
                    )
                    .abs()
                    .max()
                ),
            )
    write_report(args.out, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("fit", "benchmark", "verify", "serve"))
    p.add_argument("--geometry", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--fit", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--modes", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--allocator-mib", type=int, help="Cap the CUDA caching allocator")
    a = p.parse_args()
    if (
        min(a.threads, a.epochs, a.chunk, a.width) < 1
        or (
            a.command != "serve"
            and (a.geometry is None or a.out is None or a.out.exists())
        )
        or (a.command != "fit" and a.fit is None)
    ):
        p.error(
            "Provide positive dimensions, a new result path for offline runs, and --fit when loading a model"
        )
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda":
        if a.allocator_mib is not None:
            if a.allocator_mib <= 0:
                p.error("Use a positive CUDA allocator limit")
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, a.allocator_mib * 2**20 / total), device
            )
        torch.ones(1, dtype=torch.float64, device=device).sum().item()
    if a.command == "serve":
        serve(a, device)
    else:
        meta = json.loads((a.geometry / "manifest.json").read_text())
        {"fit": fit, "benchmark": benchmark, "verify": verify}[a.command](
            a, meta, device
        )


if __name__ == "__main__":
    main()
