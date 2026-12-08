"""Serve the frozen physical-state field on a resident L40 worker."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from dcn2_device import HEADER, PYTHON, STATS, WIDTH
from dcn3_runtime import Resident
from ssnaes_v2_common import OUT


def serve(out,site,method):
    import torch
    from dcn_cuda_graph import CapturedField
    from dcn_fit import rate
    from ssnaes_v2_field import load_choice, load_definition, physics

    torch.set_num_threads(1)
    device=torch.device("cuda:0")
    scene=load_definition(out,site,device)
    model=load_choice(out,device,method)
    cache={}
    inp,result=sys.stdin.buffer,sys.stdout.buffer
    current=None
    saved=None

    def field(t,full):
        data=scene.geometry(t["tx"])
        h,_=physics(data,*scene.radio,fast=True) if model is None else model(data,*scene.radio,fast=True)
        if full:
            return h
        reward=rate(h,h).sum(-1).to(torch.complex64)
        reward=torch.where(torch.isfinite(h).all((1,2,3)),reward,complex(float("nan"),0.))
        obs=h[:,:,:4,::8].reshape(len(h),-1)
        return torch.cat((reward[:,None],obs),1)

    result.write(b"ready")
    result.flush()
    with torch.inference_mode():
        while data:=inp.read(HEADER.size):
            n,op=HEADER.unpack(data)
            if op>=2:
                if op==2:
                    current=None
                    saved=None
                elif op==3:
                    saved=None if current is None else current.clone()
                elif op==4:
                    current=None if saved is None else saved.clone()
                else:
                    raise ValueError("Unsupported resident operation")
                torch.cuda.synchronize()
                result.write(b"ready")
                result.flush()
                continue
            count=n*WIDTH*8
            payload=inp.read(count)
            if len(payload)!=count:
                raise EOFError("Truncated physical state")
            physical=np.frombuffer(payload,dtype=np.float64).reshape(n,WIDTH).copy()
            mark=perf_counter()
            a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            a.record()
            current=torch.from_numpy(physical).to(device)
            b.record()
            values=[]
            full=bool(op)
            for part in current.split(8):
                key=(len(part),full)
                if key not in cache:
                    cache[key]=CapturedField(lambda q,full=full:field(q,full),{"tx":part})
                values.append(cache[key].run({"tx":part}))
            y=torch.cat(values)
            c.record()
            before=perf_counter()
            answer=y.cpu().numpy()
            copy_s=perf_counter()-before
            if not np.isfinite(answer).all():
                raise ValueError("Nonfinite V2 field")
            result.write(STATS.pack(a.elapsed_time(b)*.001,b.elapsed_time(c)*.001,copy_s,
                 perf_counter()-mark,torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()))
            result.write(memoryview(answer).cast("B"))
            result.flush()


class ResidentV2(Resident):
    def __init__(self,out=OUT,*,site="v3-00",method=None):
        cmd=[PYTHON,str(Path(__file__).resolve()),"--out",str(out),"--site",site]
        if method is not None:
            cmd.extend(["--method",method])
        t=perf_counter()
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        if self.proc.stdout.read(5)!=b"ready":
            raise RuntimeError(f"V2 runtime failed ({self.proc.wait()})")
        self.init_s=perf_counter()-t

    def control(self,op):
        self.proc.stdin.write(HEADER.pack(0,op))
        self.proc.stdin.flush()
        if self.proc.stdout.read(5)!=b"ready":
            raise RuntimeError(f"GPU resident control {op} failed")

    def reset(self):
        self.control(2)

    def clone_state(self):
        self.control(3)

    def restore_state(self):
        self.control(4)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--site",default="v3-00")
    p.add_argument("--method")
    args=p.parse_args()
    serve(args.out,args.site,args.method)
