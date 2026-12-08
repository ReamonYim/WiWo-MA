"""PyTorch worker. This process only needs NumPy and PyTorch."""
from argparse import ArgumentParser
import io
import json
import os
from pathlib import Path
import resource
import struct
import sys
from time import perf_counter

import numpy as np


def send(stream, arrays):
    data = io.BytesIO()
    np.savez(data, **arrays)
    stream.write(struct.pack("!Q", data.tell()))
    stream.write(data.getbuffer())
    stream.flush()


def receive(stream):
    header = stream.read(8)
    if not header:
        return None
    length, = struct.unpack("!Q", header)
    payload = stream.read(length)
    if len(payload) != length:
        raise EOFError("Incomplete tensor-worker response")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        return dict(data.items())


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def mark(device):
    if device.type == "cpu":
        return perf_counter()
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def duration(start, stop, device):
    return start.elapsed_time(stop)/1000 if device.type=="cuda" else stop-start


def residency(device):
    info = dict(device=str(device), torch_version=str(torch.__version__), compiled_CUDA=torch.version.cuda,
                cpu_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                process_cpu_s=resource.getrusage(resource.RUSAGE_SELF).ru_utime +
                              resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update(GPU=p.name, GPU_total_bytes=p.total_memory, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"))
    return info


def model_from_parameters(parameters, device):
    """Keep the legacy [input, output] orientation and Float64 tanh."""
    parameters = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(p, dtype=torch.float64, device=device))
                                         for p in parameters])
    return parameters


def forward(parameters, z):
    n = len(parameters)//2
    for i in range(n):
        z = z@parameters[i]+parameters[n+i]
        if i+1 < n:
            z = torch.tanh(z)
    return z


def forward_chunked(parameters, z, chunk):
    if len(z) <= chunk:
        return forward(parameters, z)
    return torch.cat([forward(parameters, block) for block in z.split(chunk)])


def initial(sizes, seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(0,np.sqrt(2/(a+b)),(a,b)) for a,b in zip(sizes,sizes[1:])] + [np.zeros(n) for n in sizes[1:]]


def atomic_torch(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(a, device):
    prep = perf_counter()
    data = np.load(a.cache, allow_pickle=False)
    groups = {}
    for fold in ("train","validation"):
        x = torch.tensor(data[f"{fold}_x"], dtype=torch.float64, device=device)
        y = torch.tensor(data[f"{fold}_y"], dtype=torch.float64, device=device)
        groups[fold] = (x, y, data[f"{fold}_bounds"])
    size = groups["train"][0].shape[1]
    outputs = 1 if a.kind == "proposal" else groups["train"][1].shape[1]
    parameters = model_from_parameters(initial([size,a.width,a.width,outputs],a.seed), device)
    optimizer = torch.optim.Adam(parameters, lr=1e-3, foreach=True)
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    resume = a.out/"resume.pt"
    history = []
    protocol = dict(cache_sha256=a.cache_sha256, kind=a.kind, width=a.width, seed=a.seed, epochs=a.epochs)
    payload = None
    if resume.is_file():
        saved = torch.load(resume, map_location=device, weights_only=True)
        if saved["protocol"] != protocol:
            raise ValueError("Checkpoint belongs to another fit")
        parameters.load_state_dict(saved["parameters"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = json.loads(saved["rng"])
        history, payload = saved["history"], saved["best"]
    synchronize(device)
    setup_s = perf_counter()-prep
    print(json.dumps(dict(stage="fit_setup", kind=a.kind, width=a.width, setup_s=setup_s,
                          current_epoch=len(history), candidates=len(groups["train"][0]),
                          **residency(device)), allow_nan=False), flush=True)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(len(history),a.epochs):
        start = perf_counter()
        x,y,bound = groups["train"]
        losses = []
        phases = []
        for index in rng.permutation(len(bound)-1):
            lo,hi = bound[index:index+2]
            optimizer.zero_grad(set_to_none=True)
            t0=mark(device)
            z = forward_chunked(parameters,x[lo:hi],a.chunk_rows)
            if a.kind == "proposal":
                loss = -(torch.log_softmax(z[:,0],dim=0)*y[lo:hi]).sum()
            else:
                loss = (z-y[lo:hi]).square().sum()*(.5/(hi-lo))
            t1=mark(device)
            loss.backward()
            t2=mark(device)
            grads = [p.grad for p in parameters]
            norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
            factor = (norm/5).clamp_min(1).reciprocal()
            for g in grads:
                g.mul_(factor)
            optimizer.step()
            phases.append((t0,t1,t2,mark(device)))
            losses.append(loss.detach())
        synchronize(device)
        train_s = perf_counter()-start
        subtotals = {
            key:sum(duration(events[i],events[i+1],device) for events in phases)
            for i,key in enumerate(("forward_and_loss_s","backward_s","clip_and_optimizer_s"))
        }

        valid_start = perf_counter()
        with torch.inference_mode():
            scores = []
            x,y,bound = groups["validation"]
            # Ragged state-level softmax/metrics over a batched tensor pass.
            z = forward_chunked(parameters,x,a.chunk_rows)
            for lo,hi in zip(bound[:-1],bound[1:],strict=True):
                if a.kind == "proposal":
                    scores.append(-(torch.log_softmax(z[lo:hi,0],0)*y[lo:hi]).sum())
                else:
                    scores.append((z[lo:hi]-y[lo:hi]).square().sum()/y[lo:hi].square().sum().clamp_min(1e-30))
            observations = torch.stack(scores).cpu().numpy()
            score = float(observations.mean() if a.kind=="proposal" else np.median(observations))
            train_loss = torch.stack(losses).mean().item()
        valid_s = perf_counter()-valid_start
        if not np.isfinite(score) or not np.isfinite(train_loss):
            raise ValueError("Nonfinite losses")
        if payload is None or score<payload["score"]:
            payload = dict(score=score, parameters={k:v.detach().clone() for k,v in parameters.state_dict().items()},
                           epoch=epoch+1)
        step = dict(epoch=epoch+1,train_loss=train_loss,validation=score,training_s=train_s,validation_s=valid_s,**subtotals)
        history.append(step)
        atomic_torch(resume,dict(protocol=protocol,history=history,best=payload,parameters=parameters.state_dict(),
                                 optimizer=optimizer.state_dict(),rng=json.dumps(rng.bit_generator.state)))
        print(json.dumps(dict(stage="epoch",kind=a.kind,width=a.width,**step,**residency(device)),allow_nan=False),flush=True)

    parameters.load_state_dict(payload["parameters"])
    values = {f"param{i}":p.detach().cpu().numpy() for i,p in enumerate(parameters)}
    header = {k:data[k] for k in ("mean","scale")}
    tmp = a.out/"weights.tmp"
    with tmp.open("wb") as handle:
        np.savez_compressed(handle,**header,**values)
    tmp.replace(a.out/"weights.npz")
    info = dict(protocol=protocol, history=history, best_epoch=payload["epoch"],
                best_validation=payload["score"], parameters=sum(p.numel() for p in parameters),
                setup_s=setup_s, resources=residency(device))
    tmp = a.out/"fit.tmp"
    tmp.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"fit.json")


def unit(value):
    return torch.linalg.vector_norm(value,dim=-1,keepdim=True).clamp_min(1e-14).reciprocal()*value


def field(rotation, direction, panel_pattern):
    local = (rotation.transpose(-2,-1)@direction[...,None])[...,0]
    theta = local[:,2].clamp(-1,1).acos()
    phi = torch.atan2(local[:,1],local[:,0])
    basis = torch.stack((theta.cos()*phi.cos(),theta.cos()*phi.sin(),-theta.sin()),dim=-1)
    value = (rotation@basis[...,None])[...,0]
    if panel_pattern:
        width = np.deg2rad(65.)
        loss = ((12*((theta-np.pi/2)/width).square()).clamp_max(30) +
                (12*(phi/width).square()).clamp_max(30)).clamp_max(30)
        value = value*torch.pow(10.,(8-loss)/20)[:,None]
    return value


def wave(arr, device):
    """Float64 operands after transfer, complex128 Jones and coherent phase."""
    carrier = arr["carrier"]
    offsets,legs,normals,materials,tx,rx = (arr[k] for k in ("offsets","legs","normals","materials","tx","rx"))
    speed = 299792458.
    dirs = unit(legs)
    electric = field(tx,dirs[:,0],True)
    receive_field = field(rx,-dirs[:,-1],False)
    for i in range(normals.shape[1]):
        normal,mat = normals[:,i],materials[:,i]
        incoming,outgoing = dirs[:,i],dirs[:,i+1]
        te = torch.linalg.cross(incoming,normal)
        alternative = torch.linalg.cross(incoming,torch.eye(3,dtype=torch.float64,device=device)[incoming.abs().argmin(-1)])
        te = unit(torch.where(torch.linalg.vector_norm(te,dim=-1)[:,None]<1e-9,alternative,te))
        tm_in,tm_out = torch.linalg.cross(incoming,te),torch.linalg.cross(outgoing,te)
        cosine = (incoming*normal).sum(-1).abs().clamp(1e-9,1.)
        eta = mat[:,0]-1j*mat[:,1]/(2*np.pi*carrier*8.8541878188e-12)
        root = (eta-(1-cosine.square())).sqrt()
        slab_phase = (-2j*(2*np.pi*carrier/speed)*mat[:,2]*root).exp()
        refl_te = (cosine-root)/(cosine+root)
        refl_tm = (eta*cosine-root)/(eta*cosine+root)
        refl_te = refl_te*(1-slab_phase)/(1-refl_te.square()*slab_phase)
        refl_tm = refl_tm*(1-slab_phase)/(1-refl_tm.square()*slab_phase)
        electric = ((electric*te).sum(-1)[:,None]*refl_te[:,None]*te +
                    (electric*tm_in).sum(-1)[:,None]*refl_tm[:,None]*tm_out)
        electric *= (1-mat[:,3].square()).clamp_min(0).sqrt()[:,None]
    length = torch.linalg.vector_norm(legs,dim=-1).sum(-1)[:,None]
    gain = speed/(4*np.pi*carrier*length.clamp_min(1e-9))
    return (electric*receive_field).sum(-1)[:,None]*gain*(-2j*np.pi*(length/speed)*(carrier+offsets)).exp()


class Transfer:
    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.events = {key:[] for key in ("h2d","compute","d2h")}
        self.bytes = {"h2d":0,"d2h":0}

    def timed(self, kind, call, *operands):
        begin = mark(self.device)
        result = call(*operands)
        self.events[kind].append((begin,mark(self.device)))
        return result

    def put(self, value, dtype):
        cpu = torch.as_tensor(value,dtype=dtype,device="cpu")
        if not self.cuda:
            return cpu
        self.bytes["h2d"] += cpu.numel()*cpu.element_size()
        return self.timed("h2d",lambda:cpu.to(self.device,non_blocking=True))

    def take(self, value):
        if not self.cuda:
            return value
        self.bytes["d2h"] += value.numel()*value.element_size()
        host = torch.empty_like(value,device="cpu",pin_memory=True)
        return self.timed("d2h",lambda:host.copy_(value,non_blocking=True))

    def finish(self):
        start = perf_counter()
        synchronize(self.device)
        return dict(**{f"{key}_s":sum(duration(a,b,self.device) for a,b in events)
                      for key,events in self.events.items()},
                    **{f"{key}_bytes":value for key,value in self.bytes.items()},
                    cuda_sync_wall_s=perf_counter()-start if self.cuda else 0.)


def wave_operands(raw, transfer, carrier, offsets):
    keys = ("legs","normals","materials","tx","rx")
    if any(np.asarray(raw[key]).dtype.kind != "f" for key in keys):
        raise ValueError("Physical geometry, rotations and materials must be real floating point")
    return dict(carrier=carrier,offsets=offsets,**{key:transfer.put(raw[key],torch.float64) for key in keys})


def phased_sum(args, transfer, device):
    """Execute depth-sorted wave packets and return only batch CSI."""
    shape = tuple(map(int,args["shape"]))
    offsets = transfer.put(args["offsets"],torch.float64)
    carrier = float(args["carrier"])
    result = torch.zeros((int(np.prod(shape[:-1])),shape[-1]),dtype=torch.complex128,device=device)
    for i in range(int(args["packet_count"])):
        raw = {k:args[f"{i}_{k}"] for k in ("legs","normals","materials","tx","rx")}
        operands = wave_operands(raw,transfer,carrier,offsets)
        links = transfer.put(args[f"{i}_links"],torch.long)
        def accumulate():
            result.index_add_(0,links,wave(operands,device))
        transfer.timed("compute",accumulate)
    return transfer.take(result.reshape(shape))


def verify_fit(folder, cache, cache_sha):
    """Check a finished export against its best checkpoint and optimizer on CPU."""
    with (folder/"fit.json").open() as stream:
        fit = json.load(stream)
    saved = torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
    protocol = fit["protocol"]
    if saved["protocol"] != protocol or protocol["cache_sha256"] != cache_sha:
        raise ValueError(f"Checkpoint cache or protocol mismatch: {folder}")
    if (fit["history"] != saved["history"] or
            [row["epoch"] for row in fit["history"]] != list(range(1,protocol["epochs"]+1))):
        raise ValueError(f"Incomplete epoch history: {folder}")
    best = min(fit["history"],key=lambda row:row["validation"])
    if (best["epoch"],best["validation"]) != (fit["best_epoch"],fit["best_validation"]) or (
            saved["best"]["epoch"],saved["best"]["score"]) != (fit["best_epoch"],fit["best_validation"]):
        raise ValueError(f"Best validation checkpoint mismatch: {folder}")
    with np.load(cache,allow_pickle=False) as cache_data, np.load(folder/"weights.npz",allow_pickle=False) as out:
        steps_per_epoch = len(cache_data["train_bounds"])-1
        size = len(cache_data["mean"]) if protocol["kind"]=="proposal" else cache_data["train_x"].shape[-1]
        width = protocol["width"]
        outputs = 1 if protocol["kind"]=="proposal" else cache_data["train_y"].shape[-1]
        shapes = [(size,width),(width,width),(width,outputs),(width,),(width,),(outputs,)]
        for key in ("mean","scale"):
            np.testing.assert_array_equal(out[key],cache_data[key])
        for i,shape in enumerate(shapes):
            param = out[f"param{i}"]
            last = saved["parameters"][str(i)]
            if (param.dtype != np.float64 or param.shape != shape or not np.isfinite(param).all()
                    or tuple(last.shape) != shape or not torch.isfinite(last).all()):
                raise ValueError(f"Invalid parameter {i}: {folder}")
            np.testing.assert_array_equal(param,saved["best"]["parameters"][str(i)].numpy())
        if sum(int(np.prod(shape)) for shape in shapes) != fit["parameters"]:
            raise ValueError(f"Wrong exported parameter count: {folder}")
    optimizer = saved["optimizer"]
    steps = steps_per_epoch*protocol["epochs"]
    groups = optimizer["param_groups"]
    if len(groups)!=1 or groups[0]["params"]!=list(range(len(shapes))) or (
            groups[0]["lr"],tuple(groups[0]["betas"]),groups[0]["eps"])!=(1e-3,(.9,.999),1e-8):
        raise ValueError(f"Incompatible optimizer: {folder}")
    for i,shape in enumerate(shapes):
        entry = optimizer["state"][i]
        if entry["step"].item() != steps or any(
                tuple(entry[k].shape)!=shape or not torch.isfinite(entry[k]).all()
                for k in ("exp_avg","exp_avg_sq")):
            raise ValueError(f"Incomplete Adam state: {folder}")
    return dict(steps=steps,parameters=fit["parameters"],epochs=len(fit["history"]),best_epoch=fit["best_epoch"])


def serve(device, chunk):
    models = {}
    with torch.inference_mode():
        while (args := receive(sys.stdin.buffer)) is not None:
            command = args.pop("command").item()
            if command == "quit":
                return
            start = perf_counter()
            transfer = Transfer(device)
            if command == "load":
                with np.load(args["path"].item(),allow_pickle=False) as data:
                    params = model_from_parameters([data[f"param{i}"] for i in range(6)],device)
                    models[args["name"].item()] = (params,transfer.put(data["mean"],params[0].dtype),
                                                  transfer.put(data["scale"],params[0].dtype))
                output = {}
            elif command == "score":
                params,mean,scale = models[args["name"].item()]
                z = transfer.put(args["x"],params[0].dtype)
                normalized = args.get("normalized",np.asarray(False)).item()
                result = transfer.timed("compute",lambda:forward_chunked(params,z if normalized else (z-mean)/scale,chunk))
                output = dict(scores=transfer.take(result))
            elif command == "wave":
                operands = wave_operands(args,transfer,float(args["carrier"]),transfer.put(args["offsets"],torch.float64))
                output = dict(H=transfer.take(transfer.timed("compute",wave,operands,device)))
            elif command == "wave-batch":
                output = dict(H=phased_sum(args,transfer,device))
            elif command == "aggregate":
                v = transfer.put(args["values"],torch.complex128)
                index = transfer.put(args["links"],torch.long)
                # Use complex128, preserving carrier phase and coherent field addition.
                shape = tuple(args["shape"])
                result = torch.zeros((int(np.prod(shape[:-1])),shape[-1]),dtype=torch.complex128,device=device)
                transfer.timed("compute",result.index_add_,0,index,v)
                output = dict(H=transfer.take(result.reshape(shape)))
            elif command == "info":
                output = dict(resources=np.asarray(json.dumps(residency(device),allow_nan=False)))
            else:
                raise ValueError(f"Unknown tensor command {command}")
            timing = transfer.finish()
            send(sys.stdout.buffer,dict(**{k:v.numpy() if torch.is_tensor(v) else v for k,v in output.items()},
                                        device_s=np.asarray(perf_counter()-start),
                                        **{key:np.asarray(value) for key,value in timing.items()}))


def main():
    global torch
    import torch

    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--chunk-rows",type=int,default=65536)
    p=cli.add_subparsers(dest="command",required=True)
    p.add_parser("serve")
    check = p.add_parser("verify-fit")
    check.add_argument("--folder",type=Path,required=True)
    check.add_argument("--cache",type=Path,required=True)
    check.add_argument("--cache-sha256",required=True)
    f=p.add_parser("fit")
    f.add_argument("--kind",choices=("proposal","direct"),required=True)
    f.add_argument("--cache",type=Path,required=True)
    f.add_argument("--cache-sha256",required=True)
    f.add_argument("--out",type=Path,required=True)
    for key in ("width","seed","epochs"):
        f.add_argument(f"--{key}",type=int,required=True)
    a=cli.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA requires a GPU-visible terminal")
    if device.type=="cuda":
        # Require a real, synchronized CUDA kernel before claiming device use.
        torch.ones(128,dtype=torch.float64,device=device).square_().sum().item()
    if a.command=="verify-fit":
        print(json.dumps(verify_fit(a.folder,a.cache,a.cache_sha256),allow_nan=False))
    elif a.command=="fit":
        fit(a,device)
    else:
        serve(device,a.chunk_rows)


if __name__=="__main__":
    main()
