"""Resident batched Full64 field, Actor visibility, observations and reward."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from dcn2_device import HEADER, PYTHON, STATS, WIDTH, Device


def field_backend(dataset,location,site,version,meshfile,device):
    from dcn2_device import pose
    from dcn_fit import forecast,runtime_load,rate
    import torch
    if version=="v2":
        atlas,model,ret=runtime_load(dataset,location,device)
        def calculate(packet):
            return forecast(atlas,model,pose(packet),ret["cal"],ret["protocol"]["kind"],ret["dynamic"])[0]
    else:
        from dcn2_fit import geometry,load_atlas
        from dcn3_fit import read_checkpoint
        from dcn3_mesh import Mesh,modal_mesh
        model,ret=read_checkpoint(location.parent,dataset,device)
        meta=json.loads((dataset/"manifest.json").read_text())
        radio=meta["radio"]
        count=radio["num_subcarriers"]
        off=(np.arange(count,dtype=float)-(count-1)/2)*radio["subcarrier_spacing_hz"]
        atlas=load_atlas(dataset,meta,site,ret["spec"]["count"],off,device)
        mesh=Mesh(meshfile,device)
        def calculate(packet):
            x=pose(packet)
            raw=geometry(atlas,x)
            exact=modal_mesh(atlas,x,raw,mesh) if model.kind in ("mesh","learn","high") else None
            field, _ = model(atlas,x,raw,ret["calibration"][site],exact)
            channel, _, _ = field
            return channel

    def score(packet):
        channel=calculate(packet)
        reward=rate(channel,channel).sum(-1).to(torch.complex64)
        reward=torch.where(torch.isfinite(channel).all((1,2,3)),reward,complex(float("nan"),0.))
        obs=channel[:,:,:4,::8].reshape(len(channel),-1)
        return torch.cat((reward[:,None],obs),1)
    return calculate,score


def serve(dataset,location,site,version,meshfile):
    import torch
    from dcn_cuda_graph import CapturedField
    torch.set_num_threads(1)
    device=torch.device("cuda:0")
    calc,score=field_backend(dataset,location,site,version,meshfile,device)
    cache={}
    inp,out=sys.stdin.buffer,sys.stdout.buffer
    out.write(b"ready");out.flush()
    with torch.inference_mode():
        while data:=inp.read(HEADER.size):
            n,full=HEADER.unpack(data)
            cpu=np.frombuffer(inp.read(n*WIDTH*8),dtype=np.float64).reshape(n,WIDTH).copy()
            start=perf_counter()
            event0,event1,event2=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            event0.record()
            packet=torch.from_numpy(cpu).to(device)
            event1.record()
            answer=[]
            # Batch larger than a tile retains outputs and scene data in GPU
            # memory. Event timing includes decode, geometry, wave and reward.
            block=8
            for i in range(0,n,block):
                chunk=packet[i:i+block]
                key=(len(chunk),bool(full))
                if key not in cache:
                    call=calc if full else score
                    def op(prior,call=call):
                        return call(prior["tx"])
                    cache[key]=CapturedField(op,dict(tx=chunk))
                answer.append(cache[key].run(dict(tx=chunk)))
            result=torch.cat(answer)
            event2.record()
            copy_start=perf_counter()
            cpu=result.cpu().numpy()
            copy_s=perf_counter()-copy_start
            h2d=event0.elapsed_time(event1)*.001
            total=event1.elapsed_time(event2)*.001
            # The final transfer is synchronous and includes any wait for
            # previously queued kernels. GPU events isolate compute above.
            if not np.isfinite(cpu).all():
                raise ValueError("Nonfinite Full64 field or observation")
            out.write(STATS.pack(h2d,total,copy_s,perf_counter()-start,
                       torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()))
            out.write(memoryview(cpu).cast("B"));out.flush()


class Resident(Device):
    def __init__(self,data,checkpoint,*,site="v3-00",version="v3",mesh=None):
        cmd=[PYTHON,str(Path(__file__).resolve()),"--data",str(data),"--checkpoint",str(checkpoint),
             "--site",site,"--version",version]
        if mesh is not None:
            cmd.extend(("--mesh",str(mesh)))
        t=perf_counter()
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        if self.proc.stdout.read(5)!=b"ready":
            raise RuntimeError(f"Resident GPU worker failed to initialize ({self.proc.wait()})")
        self.init_s=perf_counter()-t

    def query(self,packet,full=False):
        expected=packet.shape==(len(packet),WIDTH) and packet.dtype==np.float64
        if not expected:
            raise ValueError("Invalid physical endpoint packet")
        start=perf_counter()
        self.proc.stdin.write(HEADER.pack(len(packet),full))
        self.proc.stdin.write(memoryview(packet).cast("B"))
        self.proc.stdin.flush()
        r=self.proc.stdout.read(STATS.size)
        if len(r)!=STATS.size:
            raise EOFError("GPU worker closed before returning a valid response")
        shape=(len(packet),40,64,64) if full else (len(packet),1+40*4*8)
        data=np.frombuffer(self.proc.stdout.read(int(np.prod(shape))*8),dtype=np.complex64).reshape(shape)
        self.last=dict(zip(("H2D_s","GPU_graph_s","output_wait_copy_s","worker_s","allocated","reserved"),
                           STATS.unpack(r),strict=True))
        self.last["transport_s"]=perf_counter()-start
        return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--mesh",type=Path)
    p.add_argument("--site",default="v3-00")
    p.add_argument("--version",choices=("v2","v3"),default="v3")
    a=p.parse_args()
    serve(a.data,a.checkpoint,a.site,a.version,a.mesh)
