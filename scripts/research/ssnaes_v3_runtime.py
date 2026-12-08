"""GPU-resident Full64 output with exact endpoint-local static caching."""

import argparse
from pathlib import Path
from subprocess import PIPE, Popen
import sys
from time import perf_counter

import numpy as np

from dcn2_device import HEADER, PYTHON, STATS, WIDTH
from ssnaes_v2_runtime import ResidentV2
from ssnaes_v3_common import OUT, V2


def predict_function(out,site,method,device):
    import torch

    from dcn2_device import pose
    from dcn4_city import read
    from ssnaes_v2_field import load_definition,physics,synthesize
    from ssnaes_v2_numeric import dense
    from ssnaes_v3_field import Evolution
    from ssnaes_v3_fit import geometric_features,load_model
    from ssnaes_v3_mixed import Mixed

    selected=read(out/"fit/frozen.json")["selected"] if method is None else method
    if selected=="physics-v2":
        previous=load_definition(V2,site,device)
        return lambda p:physics(previous.geometry(p),*previous.radio,fast=True)[0],None
    e=Evolution(out,site,device)
    m=Mixed(out,device,e.reflector) if selected!="recovery" else None
    model=None if selected in ("recovery","mixed") else load_model(out,selected,device)
    carrier,f=e.radio

    def calc(p,prepared=None):
        x=pose(p)
        a,b=e.base(x,e.prepare(x) if prepared is None else prepared)
        ids,plane,count=e.table
        g,l,angle,known=e.reflector.dense(x,ids,plane,count)
        interaction=0. if m is None else m.readout(x)
        if model is not None and model.kind=="coefficient":
            from ssnaes_v3_field import features
            v=features(x,g,l,angle,e.reflector.laws[ids])
            z=torch.view_as_complex(model.net(v).tanh().contiguous())
            g=g*(1.+.45*z)
        a1=synthesize(g,l,carrier,f,known,True)
        if model is not None and model.kind=="dynamic":
            coord,distance=geometric_features(x)
            z=torch.view_as_complex(model.net(coord).tanh().contiguous())*.0002
            z=z*((a1.abs().amax(-1)>0)|(interaction.abs().amax(-1)>0))
            return a+b+dense(z,distance,carrier,f).to(torch.complex64)
        return a+b+a1+interaction

    return calc,e


def serve(out,site,method):
    import torch

    from dcn2_device import pose
    from dcn_cuda_graph import CapturedField
    from dcn_fit import rate

    torch.set_num_threads(1)
    device=torch.device("cuda:0")
    calc,scene=predict_function(out,site,method,device)
    graph={}
    reusable={}
    inp,result=sys.stdin.buffer,sys.stdout.buffer
    current=saved=None

    def finish(h,full):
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
                    current=saved=None
                    reusable.clear()
                elif op==3:
                    saved=None if current is None else current.clone()
                elif op==4:
                    current=None if saved is None else saved.clone()
                    reusable.clear()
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
            p=np.frombuffer(payload,dtype=np.float64).reshape(n,WIDTH).copy()
            start=perf_counter()
            a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            a.record()
            current=torch.from_numpy(p).to(device)
            b.record()
            full=bool(op)
            answers=[]
            for i,part in enumerate(current.split(8)):
                key=(len(part),full)
                tag=p[i*8:i*8+len(part),:624].tobytes() if scene is not None and n<=8 else None
                pair=reusable.get(key)
                if tag is not None and pair and pair[0]==tag:
                    if pair[1] is None:
                        geometry=scene.prepare(pose(part),cache_wave=True)
                        capture=CapturedField(lambda x,g=geometry:finish(calc(x["tx"],g),full),{"tx":part})
                        reusable[key]=(tag,capture)
                    answers.append(reusable[key][1].run({"tx":part}))
                else:
                    if key not in graph:
                        graph[key]=CapturedField(lambda x,full=full:finish(calc(x["tx"]),full),{"tx":part})
                    answers.append(graph[key].run({"tx":part}))
                    if tag is not None:
                        reusable[key]=(tag,None)
            h=torch.cat(answers)
            c.record()
            last=perf_counter()
            answer=h.cpu().numpy()
            copy=perf_counter()-last
            if not np.isfinite(answer).all():
                raise ValueError("Nonfinite V3 field")
            result.write(STATS.pack(a.elapsed_time(b)*.001,b.elapsed_time(c)*.001,copy,perf_counter()-start,
                                   torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()))
            result.write(memoryview(answer).cast("B"))
            result.flush()


class ResidentV3(ResidentV2):
    def __init__(self,out=OUT,*,site="v3-00",method=None):
        cmd=[PYTHON,str(Path(__file__).resolve()),"--out",str(out),"--site",site]
        if method is not None:
            cmd.extend(["--method",method])
        start=perf_counter()
        self.proc=Popen(cmd,stdin=PIPE,stdout=PIPE)
        if self.proc.stdout.read(5)!=b"ready":
            raise RuntimeError(f"V3 runtime failed ({self.proc.wait()})")
        self.init_s=perf_counter()-start


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--site",default="v3-00")
    parser.add_argument("--method")
    a=parser.parse_args()
    serve(a.out,a.site,a.method)
