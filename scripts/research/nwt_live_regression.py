"""Validate fused wave execution on archived Town02 poses and time each live model."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from nwt_accel_physics import aggregate
from nwt_accel_pipeline import Tensor, atomic_json, event, online_batch, online_query
from nwt_accelerated import build, completed_fits, digest_folds, legacy, read, read_fold
from nwt_native_results import complex_errors, evaluate_actions
from nwt_production import BASE, RUN_ROOT, read_schedule
from nwt_proposal_eval import direct_features
from wiwo_ma.neural_sim_v2.train import percentiles


def live_state(archived):
    state = dict(archived)
    for side in ("tx","rx"):
        for key in ("port_positions","port_orientations_rad"):
            name = f"{side}_{key}"
            state[name] = np.asarray(archived[name],dtype=np.float32)
            np.testing.assert_array_equal(state[name].astype(np.float64),archived[name])
    return state


def run_cases(memory, validation, tensor, weights, amplitude):
    rows = next(iter(validation.values()))
    tags = ("control","positive","combined")
    archived = [rows[tag][1] for tag in tags]
    states = [live_state(s) for s in archived]
    for name,path in weights.items():
        tensor.load(name,path)
    controls = []
    for i in range(3):
        s=read(BASE/"town-gpu-formal"/f"nominal_{i}"/"physical-state.json")
        tx=np.asarray(s["tx_port_positions"][:1],dtype=np.float64)
        rx=np.asarray(s["rx_port_positions"][:1],dtype=np.float64)
        controls.append(bool(memory._blocked(tx,rx,s["actors"])[0]))
    if controls!=[False,True,False]:
        raise ValueError("Compiled visibility changed the frozen vehicle blockage witness")

    geometry = []
    for original, state in zip(archived,states,strict=True):
        picks = memory.prepare(state).variants
        sample = np.concatenate([picks[memory.depth[picks]==k][:8] for k in (0,1,2,3)])
        actual,valid,_ = memory.waves(state,sample,tensor)
        for row,idx in enumerate(sample):
            ref = memory.execute(original,memory.variants[idx],"finite")
            if bool(ref)!=bool(valid[row]):
                raise ValueError("Finite surface or visibility disagrees with scalar implementation")
            if ref:
                np.testing.assert_allclose(actual[row],ref[0][1][0],rtol=1e-8,atol=2e-12)
        geometry.append(dict(candidates=len(sample),valid=int(valid.sum())))

    parity = {}
    truth = {tag:rows[tag][2] for tag in tags}
    noise = read_schedule()["repeat_floor"]
    for budget in (4,8,16):
        reference = online_batch(memory,archived,tensor,budget=budget,name="1m")
        fused = online_batch(memory,states,tensor,budget=budget,name="1m",wave=tensor)
        for (ref,old),(current,new) in zip(reference,fused,strict=True):
            if old["support"]!=new["support"]:
                raise ValueError("Batched path support or order mismatch")
            np.testing.assert_allclose(current,ref,rtol=1e-8,atol=2e-12)
        old = evaluate_actions(truth,dict(zip(tags,(h for h,_ in reference),strict=True)),noise)
        new = evaluate_actions(truth,dict(zip(tags,(h for h,_ in fused),strict=True)),noise)
        if (old["selected"],old["regret_bits_per_s_Hz"]) != (new["selected"],new["regret_bits_per_s_Hz"]):
            raise ValueError("Batched path changed decision or regret")
        for tag in tags[1:]:
            np.testing.assert_allclose(new["actions"][tag]["delta_nmse"],old["actions"][tag]["delta_nmse"],
                                       rtol=1e-8,atol=1e-10)
        parity[str(budget)]=dict(CSI={tag:complex_errors(b[0],a[0])
                                     for tag,a,b in zip(tags,reference,fused,strict=True)},
                                 reference=old,batched=new)

    latency = {}
    for method in ("single","nearest","union","deterministic","100k","1m","direct_100k","direct_1m"):
        clock = []
        for state in states:
            start = perf_counter()
            if method in ("single","nearest","union"):
                pick = memory.prepare(state,method).variants
                fields,mask,_ = memory.waves(state,pick,tensor)
                aggregate(fields[mask],memory.links[pick[mask]],memory.shape,tensor)
            elif method.startswith("direct"):
                features = direct_features(state)
                h = tensor("score",name=np.asarray(method),x=features.reshape(-1,features.shape[-1]))["scores"]
                tones=memory.shape[-1]
                ((h[:,:tones]+1j*h[:,tones:])*amplitude).reshape(memory.shape)
            else:
                online_query(memory,state,tensor,budget=8,name=None if method=="deterministic" else method,wave=tensor)
            clock.append(perf_counter()-start)
        latency[method]=percentiles(clock)
    return dict(live_Float32_ports_compared_to_archived_Float64=True,blocked=controls,
                checked_scalar_families=geometry,paired_parity=parity,channel_query_s=latency,
                timing_scope="Three frozen validation poses, warm channel query, no mechanical advance",
                tensor=tensor.info(),tensor_operations=dict(tensor.stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--root",type=Path,default=RUN_ROOT)
    parser.add_argument("--torch-python",type=Path,default=Path("/root/anaconda3/envs/pointnet_gpu/bin/python"))
    parser.add_argument("--device",choices=("cpu","cuda:0"),required=True)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--bvh-workers",type=int,default=4)
    parser.set_defaults(scale="full64",seed=1337,epochs=12,chunk_rows=65536)
    args=parser.parse_args()
    args.root=args.root.resolve()
    args.out=args.out.resolve()
    if not args.out.is_relative_to(args.root/"accelerated") or args.out.is_relative_to(args.from_run.resolve()):
        parser.error("Use a new result file outside the source run")
    if args.out.exists():
        parser.error("Result file already exists")
    folds,paths,plan=digest_folds(args)
    with Tensor(args) as tensor:
        archived=legacy(args.root,paths,plan,args)
        weights,amplitude,source=completed_fits(args,paths,plan,archived,tensor)
        event("tensor_ready",**tensor.info())
        train=read_fold(folds,paths,plan,"train")
        val=read_fold(folds,paths,plan,"validation")
        memory=build(args,train)
        try:
            result=run_cases(memory,val,tensor,weights,amplitude)
            args.out.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(args.out,dict(**result,source=source))
        finally:
            memory.close()


if __name__=="__main__":
    main()
