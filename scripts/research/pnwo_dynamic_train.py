"""Fit and freeze the dynamic Full64 wave study, then evaluate locked test routes."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pnwo_dynamic_jones import DynamicJones, channel, response_network

WIDTHS = (22, 88, 304)
SEEDS = (1701, 1709)
GROUPS = {"train": 24, "validation": 12, "test": 12}
SOURCE = Path(__file__).resolve()


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    draft.replace(path)


class DirectField(nn.Module):
    """Parameter-matched link/OFDM comparator with no wave execution in its head."""

    def __init__(self, width):
        super().__init__()
        self.response = response_network(width)

    def forward(self, data, tones):
        coefficients = self.response(data["data_features"])
        h = torch.view_as_complex(
            coefficients[..., :8].reshape(*coefficients.shape[:-1], 4, 2).contiguous()
        )
        # Four fixed Chebyshev functions reconstruct a full response. No delay,
        # propagation phase, Jones factor or physical field is added.
        x = data["offsets"][tones].to(torch.float32) / data["offsets"].abs().max()
        basis = torch.stack(
            (torch.ones_like(x), x, 2 * x.square() - 1, 4 * x**3 - 3 * x)
        )
        value = (h @ basis.to(h.dtype)) * 1e-4
        inv = data["inverse"]
        return value[:, inv].permute(1, 0, 2, 3), coefficients[..., 8][:, inv].permute(
            1, 0, 2
        )


def load_fold(pack, split, device, frozen=None):
    folder = pack / split
    manifest = read_json(folder / "manifest.json")
    if manifest["split"] != split or len(manifest["paths"]) != GROUPS[split]:
        raise ValueError(f"Unexpected {split} geometry pack")
    if split == "test" and (
        frozen is None or manifest["frozen_fit_sha256"] != digest(frozen)
    ):
        raise ValueError("Test pack must be generated after this exact model freeze")
    result = []
    for name, checksum in manifest["paths"].items():
        path = folder / f"{name}.npz"
        if digest(path) != checksum:
            raise ValueError(f"Stale pack payload {path}")
        with np.load(path, allow_pickle=False) as arrays:
            if str(arrays["fold_sha256"]) != manifest["archive_sha256"]:
                raise ValueError(f"Unbound native target {path}")
            fields = {
                key: torch.as_tensor(arrays[key], device=device)
                for key in arrays.files
                if arrays[key].dtype.kind not in "SU"
                and (split == "test" or key not in ("static", "low", "actor_low"))
            }
            fields["meta"] = dict(
                id=name,
                route=str(arrays["route_id"]),
                step=int(arrays["frame"]),
                event=str(arrays["event"]),
            )
        if tuple(fields["target"].shape) != (3, 40, 64, 64):
            raise ValueError(f"Input does not have a full paired Full64 CFR {path}")
        result.append(fields)
    return result, manifest


def model_class(kind):
    return DynamicJones if kind == "jones" else DirectField


def actor_state(data):
    return dict(rotation_matrix=data["rotation"], velocity_m_s=data["velocity"])


def predict(kind, model, data, tones=slice(None), *, low=False):
    if kind == "direct":
        v, support = model(data, tones)
        return v, support, None
    packet = {
        k: v
        for k, v in data.items()
        if k in ("dims", "inverse", "carrier", "offsets")
        or (k.startswith("o") and k[1:2].isdigit() and (not low or k.startswith("o1_")))
    }
    packet["offsets"] = packet["offsets"][tones]
    a, support = channel(model, packet, actor_state(data), with_support=True)
    base = (
        data["low"] - data["actor_low"]
        if low
        else data["physics"] - data["actor_physics"]
    )[..., tones]
    return base + a, support, a


def delta(h):
    return h[1:] - h[:1]


def power(z):
    return (z.real.square() + z.imag.square()).sum()


def nmse(z, target, floor=1e-24):
    return power(z - target) / power(target).clamp_min(floor)


def phase_loss(z, target):
    scale = target.abs()
    mask = scale > scale.flatten(1).amax(1)[:, None, None, None] * 1e-3
    keep = mask & (scale > 0)
    a = z[keep].to(torch.complex128)
    b = target[keep].to(torch.complex128)
    cos = (a * b.conj()).real / (a.abs() * b.abs()).clamp_min(1e-24)
    return (1.0 - cos).sum() / keep.sum().clamp_min(1)


def quality(h, target):
    effect = power(target) * 1e-10
    return nmse(h, target), nmse(delta(h), delta(target), effect.clamp_min(1e-24))


def support_bce(logit, target, mask):
    # Known positive and negative links get equal class weight.
    positive = target & mask
    negative = (~target) & mask
    edge = F.softplus(-logit[positive]).sum() / positive.sum().clamp_min(1)
    quiet = F.softplus(logit[negative]).sum() / negative.sum().clamp_min(1)
    return (edge + quiet) / 2


def event_loss(prior, prior_data, current, data):
    y0, y1 = prior_data["support_target"], data["support_target"]
    known = prior_data["support_known"] & data["support_known"]
    p0, p1 = prior.sigmoid(), current.sigmoid()
    birth = (1 - p0) * p1
    death = p0 * (1 - p1)
    return (
        support_bce(torch.logit(birth.clamp(1e-6, 1 - 1e-6)), (~y0) & y1, known)
        + support_bce(torch.logit(death.clamp(1e-6, 1 - 1e-6)), y0 & (~y1), known)
    ) / 2


def objective(output, data, tones):
    h, score, actor = output
    target = data["target"][..., tones].to(h.dtype)
    absolute, movement = quality(h, target)
    rotations = h[1:] * h[:1].conj()
    rotations_target = target[1:] * target[:1].conj()
    loss = (
        0.5 * absolute
        + 2 * movement
        + 0.08 * phase_loss(h, target)
        + 0.1 * phase_loss(rotations, rotations_target)
    )
    loss = loss + 0.04 * support_bce(
        score, data["support_target"], data["support_known"]
    )
    if actor is not None:
        ref = data["target_actor"][..., tones]
        floor = (power(target) * 1e-5).clamp_min(1e-24)
        loss = (
            loss
            + 0.2 * nmse(actor, ref, floor)
            + 0.2 * nmse(delta(actor), delta(ref), floor * 1e-2)
        )
    return loss


def epoch_batches(train, phase):
    paths = defaultdict(list)
    for row in train:
        paths[row["meta"]["route"]].append(row)
    batches = []
    for track in paths.values():
        track.sort(key=lambda x: x["meta"]["step"])
        if phase:
            batches.append(track[:1])
        for i in range(phase, len(track), 2):
            batches.append(track[i : i + 2])
    return batches


@torch.inference_mode()
def val_criterion(model, kind, val):
    rows = [quality(predict(kind, model, d)[0], d["target"]) for d in val]
    values = torch.stack([torch.stack(pair) for pair in rows]).cpu().numpy()
    channel, action = np.median(values, axis=0)
    return dict(
        CSI_NMSE=float(channel),
        Delta_H_NMSE=float(action),
        score=float(0.5 * channel + 2 * action),
    )


def model_file(directory, kind, width, seed):
    return directory / f"{kind}-w{width}-s{seed}.pt"


def fit_models(a, device):
    frozen = a.out / "frozen.json"
    if frozen.exists():
        raise FileExistsError(f"Model selection is already frozen at {frozen}")
    train, tr = load_fold(a.pack, "train", device)
    val, vr = load_fold(a.pack, "validation", device)
    if tr["plan_sha256"] != vr["plan_sha256"] or {d["meta"]["route"] for d in train} & {
        d["meta"]["route"] for d in val
    }:
        raise ValueError("Development folds are not disjoint frozen trajectories")
    config = dict(
        widths=a.widths,
        seeds=a.seeds,
        epochs=a.epochs,
        fit_device=str(device),
        torch_version=torch.__version__,
        learning_rate=0.001,
        training_frequency_bins=16,
        selection=".5 × median validation CSI-NMSE + 2 × median validation action ΔH-NMSE",
        geometry_train_manifest_sha256=digest(a.pack / "train/manifest.json"),
        geometry_validation_manifest_sha256=digest(a.pack / "validation/manifest.json"),
        data_plan_sha256=tr["plan_sha256"],
        train_groups=24,
        validation_groups=12,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    conf_path = a.out / "configuration.json"
    if conf_path.exists() and read_json(conf_path) != config:
        raise ValueError("Use a fresh fit directory for a different run configuration")
    save_json(conf_path, config)
    history = {}
    for width in a.widths:
        for kind in ("jones", "direct"):
            for seed in a.seeds:
                path = model_file(a.out, kind, width, seed)
                key = f"{kind}-w{width}-s{seed}"
                journal = a.out / f"{key}.json"
                if journal.is_file() and path.is_file():
                    old = read_json(journal)
                    if old.get("complete") and old["checkpoint_sha256"] == digest(path):
                        history[key] = old
                        continue
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                net = model_class(kind)(width).to(device)
                optim = torch.optim.Adam(net.parameters(), lr=0.001)
                best = None
                epochs = []
                started = perf_counter()
                for epoch in range(a.epochs):
                    net.train()
                    steps = epoch_batches(train, epoch % 2)
                    loss_total = 0.0
                    no_supported_actor = 0
                    for i in rng.permutation(len(steps)):
                        batch = steps[i]
                        # Rotate through four interleaved 16-tone subgrids.
                        tones = slice((epoch + i) % 4, None, 4)
                        proposals = [predict(kind, net, row, tones) for row in batch]
                        loss = sum(
                            objective(output, row, tones)
                            for output, row in zip(proposals, batch, strict=True)
                        ) / len(batch)
                        if len(batch) == 2:
                            loss = loss + 0.04 * event_loss(
                                proposals[0][1], batch[0], proposals[1][1], batch[1]
                            )
                        if loss.requires_grad:
                            optim.zero_grad(set_to_none=True)
                            loss.backward()
                            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                            optim.step()
                        else:
                            # There is no learned operation when the geometry
                            # packet contains no feasible Actor interaction.
                            no_supported_actor += 1
                        loss_total += float(loss.detach())
                    net.eval()
                    criterion = val_criterion(net, kind, val)
                    log = dict(
                        epoch=epoch + 1,
                        training_loss=loss_total / len(steps),
                        batches_without_learned_support=no_supported_actor,
                        wall_s=perf_counter() - started,
                        **criterion,
                    )
                    epochs.append(log)
                    if best is None or criterion["score"] < best["score"]:
                        best = log
                        tmp = path.with_suffix(".tmp")
                        torch.save(net.state_dict(), tmp)
                        tmp.replace(path)
                    print(key, log, flush=True)
                history[key] = dict(
                    complete=True,
                    checkpoint_sha256=digest(path),
                    kind=kind,
                    width=width,
                    seed=seed,
                    epochs=epochs,
                    best=best,
                    parameters=sum(p.numel() for p in net.parameters()),
                )
                save_json(journal, history[key])
    table = {}
    for w in a.widths:
        table[str(w)] = {
            kind: float(
                np.mean(
                    [
                        v["best"]["score"]
                        for v in history.values()
                        if v["kind"] == kind and v["width"] == w
                    ]
                )
            )
            for kind in ("jones", "direct")
        }
    chosen = min(a.widths, key=lambda w: table[str(w)]["jones"])
    selected = {}
    for kind in ("jones", "direct"):
        # Evaluate the same capacity and predeclared seeds for both families.
        picked = min(
            (v for v in history.values() if v["kind"] == kind and v["width"] == chosen),
            key=lambda v: (v["best"]["score"], v["seed"]),
        )
        path = model_file(a.out, kind, chosen, picked["seed"])
        selected[kind] = dict(
            path=path.name,
            sha256=digest(path),
            width=chosen,
            seed=picked["seed"],
            parameters=picked["parameters"],
        )
    save_json(
        frozen,
        dict(
            status="frozen",
            selection_folds=["train", "validation"],
            data_plan_sha256=tr["plan_sha256"],
            config=config,
            capacity_scores=table,
            models=selected,
            model_source_sha256=digest(SOURCE.with_name("pnwo_dynamic_jones.py")),
            training_source_sha256=digest(SOURCE),
        ),
    )
    print("Frozen", selected, flush=True)


def reference_rates(h, beams=None):
    observed = np.moveaxis(h, -1, 0)
    b = observed if beams is None else np.moveaxis(beams, -1, 0)
    b = b.conj() / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-15)
    coupling = abs(observed @ b.swapaxes(-2, -1)) ** 2 / observed.shape[1]
    signal = np.diagonal(coupling, axis1=-2, axis2=-1)
    interference = np.maximum(coupling.sum(-1) - signal, 0)
    return float(np.log2(1 + signal / (interference + 1e-8)).mean(axis=0).sum())


def ratio(x, y):
    return float(np.sum(abs(x - y) ** 2) / max(float(np.sum(abs(y) ** 2)), 1e-24))


def phase95(x, y):
    threshold = abs(y).max() * 0.001
    selected = abs(y) > threshold
    if selected.any():
        error = abs(np.angle(x[selected] * y[selected].conj()))
        # A zero estimate for a nonzero reference has no phase.
        error[x[selected] == 0] = np.pi
        return float(np.quantile(error, 0.95))
    return None


def measures(target, current):
    change, estimate = target[1:] - target[:1], current[1:] - current[:1]
    true_scores = [reference_rates(h) for h in target]
    pred_scores = [reference_rates(h) for h in current]
    action = int(np.argmax(pred_scores))
    return dict(
        CSI=[ratio(p, h) for p, h in zip(current, target, strict=True)],
        Delta_H=[ratio(p, h) for p, h in zip(estimate, change, strict=True)],
        phase=[phase95(p, h) for p, h in zip(current, target, strict=True)],
        delta_phase=[
            phase95(p * current[0].conj(), h * target[0].conj())
            for p, h in zip(current[1:], target[1:], strict=True)
        ],
        native_sum_rate=true_scores[action],
        native_mrt_regret=max(true_scores) - true_scores[action],
        deployed_mrt_rate=reference_rates(target[action], current[action]),
        action=action,
        native_action=int(np.argmax(true_scores)),
    )


def describe(numbers):
    values = [v for v in numbers if v is not None]
    if not values:
        return None
    return dict(
        n=len(values),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


def counts(y, prediction, mask):
    return np.asarray(
        [
            np.count_nonzero(mask & y & prediction),
            np.count_nonzero(mask & ~y & prediction),
            np.count_nonzero(mask & y & ~prediction),
        ],
        dtype=int,
    )


def classify_events(records):
    support, born, lost = (np.zeros(3, int) for _ in range(3))
    prior = {}
    for key, y, p, known in records:
        route, step = key["route"], key["step"]
        support += counts(y, p, known)
        if route in prior:
            i, b, q, k = prior[route]
            if i + 1 != step:
                raise ValueError("Non-consecutive recorded dynamic event")
            born += counts((~b) & y, (~q) & p, k & known)
            lost += counts(b & (~y), q & (~p), k & known)
        prior[route] = step, y, p, known

    def report(stats):
        tp, fp, fn = map(int, stats)
        return dict(
            TP=tp,
            FP=fp,
            FN=fn,
            f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        )

    return {
        k: report(v)
        for k, v in zip(
            ("presence", "birth", "death"), (support, born, lost), strict=True
        )
    }


def individual(packet, arm):
    inverse = packet["inverse"][arm]
    users, nposes = map(int, packet["dims"])
    n = len(inverse)
    mapping = torch.full((nposes,), -1, dtype=torch.int64, device=inverse.device)
    mapping[inverse] = torch.arange(n, device=inverse.device)
    result = dict(
        dims=torch.tensor([users, n], device=inverse.device),
        inverse=torch.arange(n, device=inverse.device)[None],
        carrier=packet["carrier"],
        offsets=packet["offsets"],
    )
    for order in (1, 2, 3):
        prefix = f"o{order}_"
        if prefix + "link" not in packet:
            continue
        link = packet[prefix + "link"]
        port = mapping[link % nposes]
        keep = port >= 0
        result.update({k: v[keep] for k, v in packet.items() if k.startswith(prefix)})
        result[prefix + "link"] = (link[keep] // nposes) * n + port[keep]
    return result


def load_locked(directory, device):
    path = directory / "frozen.json"
    frozen = read_json(path)
    original_fit = directory / "fit-source.py"
    if frozen["training_source_sha256"] != digest(SOURCE):
        # A post-freeze evaluator correction may reuse the checkpoint only if
        # the exact archived fit and every pre-evaluation function coincide.
        cut = b"\ndef reference_rates("
        if (not original_fit.is_file()
                or digest(original_fit) != frozen["training_source_sha256"]
                or original_fit.read_bytes().split(cut, 1)[0] != SOURCE.read_bytes().split(cut, 1)[0]):
            raise ValueError("Training implementation differs from the frozen fit")
    if (
        frozen["status"] != "frozen"
        or frozen["model_source_sha256"]
        != digest(SOURCE.with_name("pnwo_dynamic_jones.py"))
    ):
        raise ValueError(
            "Trained model implementation is no longer the frozen implementation"
        )
    models = {}
    for kind, row in frozen["models"].items():
        model = model_class(kind)(row["width"]).to(device).eval()
        weight = directory / row["path"]
        if digest(weight) != row["sha256"]:
            raise ValueError("Frozen checkpoint changed")
        model.load_state_dict(
            torch.load(weight, map_location=device, weights_only=True)
        )
        models[kind] = model
    return path, frozen, models


@torch.inference_mode()
def evaluate(a, device):
    from copy import deepcopy

    path, binding, models = load_locked(a.out, device)
    test, manifest = load_fold(a.pack, "test", device, path)
    if manifest["plan_sha256"] != binding["data_plan_sha256"]:
        raise ValueError("Frozen model and test archive use different plans")
    results, events, recovery = (defaultdict(list) for _ in range(3))
    solo_parity = []
    precise_parity = []
    precise = deepcopy(models["jones"]).double()
    coverage = np.zeros(2, int)
    for d in test:
        h, logit, part = predict("jones", models["jones"], d)
        direct_h, direct_logit, _ = predict("direct", models["direct"], d)
        low_h, low_logit, _ = predict("jones", models["jones"], d, low=True)
        solo = torch.cat(
            [
                channel(models["jones"], individual(d, i), actor_state(d))
                for i in range(3)
            ]
        )
        solo = solo + d["physics"] - d["actor_physics"]
        # The learned head uses Float32. Different GEMM shapes can round the
        # same operation differently. Verify batch algebra with a Float64 head
        # loaded from the exact same checkpoint, then audit production parity
        # under the native CIR/CFR numerical agreement criterion.
        torch.testing.assert_close(solo, h, atol=2e-10, rtol=3e-5)
        p_batch = channel(precise, d, actor_state(d)) + d["physics"] - d["actor_physics"]
        p_solo = torch.cat([channel(precise, individual(d, i), actor_state(d)) for i in range(3)])
        p_solo = p_solo + d["physics"] - d["actor_physics"]
        torch.testing.assert_close(p_solo, p_batch, atol=1e-13, rtol=1e-10)
        solo_parity.append(float((solo - h).abs().max()))
        precise_parity.append(float((p_solo - p_batch).abs().max()))
        candidate = d["support_count"] > 0
        none = torch.zeros_like(candidate)
        for name, field, active in (
            ("static_PNWO", d["static"], none),
            (
                "pure_physical_dynamic_visibility_only",
                d["physics"] - d["actor_physics"],
                none,
            ),
            ("dynamic_Jones_no_learning", d["physics"], candidate),
            ("proposed", h, logit >= 0),
            ("direct_matched", direct_h, (direct_logit >= 0) & candidate),
            ("neural_without_high_order", low_h, low_logit >= 0),
            ("neural_unshared", solo, logit >= 0),
        ):
            target = d["target"].cpu().numpy()
            current = field.cpu().numpy()
            stats = measures(target, current)
            labels = d["meta"]
            results[name].append(dict(**labels, **stats))
            events[name].append(
                (
                    labels,
                    d["support_target"].cpu().numpy(),
                    active.cpu().numpy(),
                    d["support_known"].cpu().numpy(),
                )
            )
            if labels["event"] in {"deep_block", "recovered"}:
                user, tx = d["witness"].cpu().tolist()
                # Direct-path visibility is observed from the geometry operator.
                # The data comparator provides only a CFR and has no direct-ray identity.
                hit = None
                if name != "direct_matched":
                    prediction = (
                        True
                        if name == "static_PNWO"
                        else bool(d["input_los"][0, user, tx])
                    )
                    hit = prediction == bool(d["target_los"][0, user, tx])
                recovery[name].append(
                    dict(
                        **labels,
                        native_visible=bool(d["target_los"][0, user, tx]),
                        visibility_correct=hit,
                        channel_NMSE=ratio(current[0, user, tx], target[0, user, tx]),
                        native_power=float(np.mean(abs(target[0, user, tx]) ** 2)),
                        prediction_power=float(np.mean(abs(current[0, user, tx]) ** 2)),
                    )
                )
        coverage += d["support_matches"].cpu().numpy().sum(0)
        print("test", d["meta"]["id"], "actor rows", int(candidate.sum()), flush=True)
    table = {}
    for name, rows in results.items():
        row = {}
        for key in ("CSI", "Delta_H", "phase", "delta_phase"):
            row[key] = describe([v for group in rows for v in group[key]])
        for key in ("native_sum_rate", "native_mrt_regret", "deployed_mrt_rate"):
            row[key] = describe([group[key] for group in rows])
        row["top1"] = dict(
            correct=sum(r["action"] == r["native_action"] for r in rows),
            groups=len(rows),
        )
        row["support"] = classify_events(events[name])
        row["LOS_probe"] = recovery[name]
        row["groups"] = rows
        table[name] = row
    output = a.out / "test.json"
    if output.exists():
        raise FileExistsError(output)
    save_json(
        output,
        dict(
            frozen_sha256=digest(path),
            test_states=36,
            test_tracks=sorted({r["meta"]["route"] for r in test}),
            device=str(device),
            support_match_2mm=dict(
                matched=int(coverage[0]), raw_identities=int(coverage[1])
            ),
            no_sharing_csi_max_abs=max(solo_parity),
            no_sharing_float64_head_csi_max_abs=max(precise_parity),
            evaluation_source_sha256=digest(SOURCE),
            models=table,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "test"))
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--widths", nargs="+", type=int, default=list(WIDTHS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    if min(a.epochs, a.threads, *a.widths) < 1 or len(set(a.seeds)) < 2:
        p.error("Use at least two seeds and positive widths and resource bounds")
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("PyTorch CUDA is unavailable in this execution namespace")
    if device.type == "cuda":
        print(torch.cuda.get_device_properties(device), flush=True)
    (fit_models if a.stage == "fit" else evaluate)(a, device)


if __name__ == "__main__":
    main()
