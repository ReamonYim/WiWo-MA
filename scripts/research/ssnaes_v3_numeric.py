"""Verify Full64 endpoint cache, FP64 mixed propagation, graph and reward parity."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from dcn2_device import pose
from dcn4_city import digest, read, write_json
from ssnaes_v2_field import geometry_packets
from ssnaes_v2_numeric import dense, errors, timed
from ssnaes_v3_common import OUT
from ssnaes_v3_field import Evolution
from ssnaes_v3_mixed import Mixed, trace


@torch.inference_mode()
def audit(out):
    target=out/"numeric-v3.json"
    if target.exists():
        return
    d=torch.device("cuda:0")
    plan=read(out/"plan.json")
    result=[]
    worst=0.
    old_static_worst=0.
    modal_parity=[]
    actor_motion_cache=[]
    for row in plan["trajectories"][:10]:
        engine=Evolution(out,row["site"],d,physical_los=False)
        mixed=Mixed(out,d,engine.reflector)
        packet=geometry_packets(out,row)
        for i in (0,7,14):
            p=torch.as_tensor(packet[i:i+1],device=d)
            x=pose(p)
            a=engine(p)
            key=packet[i:i+1,:624].tobytes()
            b=engine(p,key=key)
            c=engine(p,key=key)
            torch.testing.assert_close(a[0],b[0],rtol=0.,atol=0.)
            torch.testing.assert_close(b[0],c[0],rtol=0.,atol=0.)
            assert engine.hits>=1
            static=engine.static.readout(x)
            captured=engine.cache[0]
            from ssnaes_v3_field import update
            delta=max(float(abs(j-k).max()) for j,k in zip(static,update(engine.static,x,captured),strict=True))
            old_static_worst=max(old_static_worst,delta)
            assert delta<=2.e-9
            a1=engine(p,fast=False)[1]
            parity=errors(a[1],a1) if a1.abs().any() else dict(maximum=0.,relative_nmse=0.)
            worst=max(worst,parity["maximum"])
            assert parity["maximum"]<=2.e-9
            h=mixed.readout(x)
            explicit=torch.zeros((40*64,64),dtype=torch.complex128,device=d)
            for order,(link,*parts) in mixed.rows.items():
                gain,length,_=trace(x,link,*parts,mixed.r,order)
                for k,field in zip(link.tolist(),dense(gain,length,*engine.radio)[0],strict=True):
                    explicit[k]+=field
            np.testing.assert_array_equal(h[0].cpu().numpy(),explicit.reshape(40,64,64).to(torch.complex64).cpu().numpy())
            modal_parity.append(float((h-explicit.reshape(1,40,64,64).to(torch.complex64)).abs().max()))
            result.append(dict(id=row["id"],index=i,first_actor=parity,static_max_abs=delta))
        same=np.flatnonzero(np.all(packet[1:,:624]==packet[:-1,:624],axis=1))
        if len(same):
            i=int(same[0])
            before,after=(torch.as_tensor(z[None],device=d) for z in packet[i:i+2])
            key=packet[i,:624].tobytes()
            engine(before,key=key)
            cached=engine(after,key=key)[0]
            fresh=engine(after)[0]
            torch.testing.assert_close(cached,fresh,rtol=0.,atol=0.)
            actor_motion_cache.append(dict(id=row["id"],indices=[i,i+1],max_abs=float(abs(cached-fresh).max())))
    from dcn_cuda_graph import CapturedField
    from dcn_fit import rate
    from ssnaes_v3_runtime import predict_function
    for method in ("physics-v2","recovery","mixed"):
        predict,scene=predict_function(out,"v3-00",method,d)
        p=torch.as_tensor(geometry_packets(out,plan["trajectories"][0])[:1],device=d)
        g=CapturedField(lambda q:predict(q["tx"]),{"tx":p})
        h=g.run({"tx":p}).clone()
        ref=predict(p)
        np.testing.assert_array_equal(h.cpu().numpy(),ref.cpu().numpy())
        np.testing.assert_array_equal(rate(h,h).cpu().numpy(),rate(ref,ref).cpu().numpy())
        cached=None
        if scene is not None:
            prior=scene.prepare(pose(p),cache_wave=True)
            repeat=CapturedField(lambda q:predict(q["tx"],prior),{"tx":p})
            torch.testing.assert_close(repeat.run({"tx":p}),ref,rtol=0.,atol=0.)
            cached=timed(lambda:repeat.run({"tx":p}),80)
        result.append(dict(method=method,graph_max_abs=float(abs(h-ref).max()),
                      hot_gpu=timed(lambda:g.run({"tx":p}),80),fixed_endpoints_cached_gpu=cached))
    write_json(target,dict(device=torch.cuda.get_device_name(d),samples=result,actor_spectrum_worst=worst,
        exact_static_refactor_max_abs=old_static_worst,mixed_explicit_sum_max_abs=max(modal_parity),threshold=2.e-9,
        endpoints_changed=True,phase_dtype="FP64",mixed_and_static_jones_dtype="FP64/complex128",
        exact_actor_motion_cache=actor_motion_cache,geometry_bank_sha256=digest(out/"face-bank.json"),
        mixed_bank_sha256=digest(out/"mixed-bank.json")))


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,default=OUT)
    audit(a.parse_args().out)
