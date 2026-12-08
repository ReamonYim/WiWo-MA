"""GPU-resident propagation state for legal continuous Full64 queries."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from dcn2_device import HEADER, PYTHON, STATS, WIDTH
from dcn3_runtime import Resident
from dcn4_city import ROOT


OUT=ROOT/"artifacts/scene_specific_action_evolution_v1"


def serve(out, episode_id, method, uncaptured=False):
    import torch
    from dcn2_device import pose
    from dcn_fit import rate
    from ssnaes_model import features, delta_scale
    from ssnaes_physics import InitialCIR, SceneBase
    from ssnaes_train import load

    torch.set_num_threads(1)
    d=torch.device("cuda:0")
    a,r,e,h,ck=load(out,12,d)
    model=h if method=="hybrid" else e if method=="experts" else r
    nominal=ck["nominal"]
    base=SceneBase(out,d)
    f=torch.as_tensor(base.frequency,device=d,dtype=torch.float64)
    setup_file=out/"dataset"/f"{episode_id}-anchor.npz"
    with np.load(setup_file,allow_pickle=False) as values:
        anchor=InitialCIR(values,base.frequency,d,fused=True)
        hit=torch.as_tensor(values["initial_packet"],device=d)
    start_cir,start_l=anchor.query(pose(hit))
    hard=anchor.H0[None]
    previous=None
    cloned=None
    step=0
    cache={}
    inp,out_stream=sys.stdin.buffer,sys.stdout.buffer

    def clone(prior):
        data,index=prior
        return tuple(x.clone() for x in data),index

    def wave(u,x0,q0,c0,l0,correct):
        z=pose(u)
        if method=="absolute" or method=="v4":
            p=base.absolute(z,fused=True)[0]
            if method=="absolute":
                length=(z["tx"][:,None]-z["rx"][:,:,None]).norm(dim=-1)
                guess=a(features(u,nominal),p,delta_scale(length,f))
            else:
                guess=p
            return guess,torch.zeros_like(p),l0
        cir,l=anchor.query(z)
        if method=="cir":
            return cir,cir,l
        x,m=features(u,nominal,x0)
        estimate=model(x,m,q0,c0,cir,delta_scale(l,f),delta_scale(l-l0,f))
        if correct:
            p=base.absolute(z,fused=True)[0]
            length=(z["tx"][:,None]-z["rx"][:,:,None]).norm(dim=-1)
            absolute=a(features(u,nominal),p,delta_scale(length,f))
            estimate=.80*estimate+.20*absolute
        return estimate,cir,l

    def result(u,x0,q0,c0,l0,correct,full):
        guess,rcir,l=wave(u,x0,q0,c0,l0,correct)
        guess=guess.to(torch.complex64)
        if full:
            obs=guess
        else:
            rr=rate(guess,guess).sum(-1).to(torch.complex64)
            obs=torch.cat((rr[:,None],guess[:,:,:4,::8].reshape(len(guess),-1)),dim=1)
        return guess,rcir,l,obs

    def accel(src,correct,full):
        key=(len(src[0]),correct,full)
        if uncaptured:
            return result(*src,correct,full)
        if key not in cache:
            values=tuple(q.clone() for q in src)
            warm=torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(3):
                    result(*values,correct,full)
            torch.cuda.current_stream().wait_stream(warm)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=warm):
                memory=result(*values,correct,full)
            cache[key]=graph,values,memory
        graph,values,memory=cache[key]
        for dest,item in zip(values,src,strict=True):
            dest.copy_(item)
        graph.replay()
        return tuple(x.clone() for x in memory)

    out_stream.write(b"ready")
    out_stream.flush()
    with torch.inference_mode():
        while header:=inp.read(HEADER.size):
            n,op=HEADER.unpack(header)
            if op==2:
                previous=(hit.expand(n,-1).contiguous(),hard.expand(n,-1,-1,-1).contiguous(),
                          start_cir.expand(n,-1,-1,-1).contiguous(),start_l.expand(n,-1,-1).contiguous())
                step=0
                torch.cuda.synchronize()
                out_stream.write(b"ready")
                out_stream.flush()
                continue
            if op in (3,4):
                if op==3:
                    cloned=clone((previous,step))
                else:
                    previous,step=clone(cloned)
                torch.cuda.synchronize()
                out_stream.write(b"ready")
                out_stream.flush()
                continue
            num=inp.read(n*WIDTH*8)
            assert len(num)==n*WIDTH*8 and n==len(previous[0])
            array=np.frombuffer(num,dtype=np.float64).reshape(n,WIDTH).copy()
            t=perf_counter()
            begin, h2d, end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            begin.record()
            x=torch.from_numpy(array).to(d)
            h2d.record()
            outputs=[]
            joints=[]
            step+=1
            correct=method=="hybrid" and step%8==0
            for lo in range(0,n,4):
                idx=slice(lo,lo+4)
                src=(x[idx],*[v[idx] for v in previous])
                est,cir,l,obs=accel(src,correct,bool(op))
                joints.append((est,cir,l))
                outputs.append(obs)
            previous=(x,*(torch.cat(q) for q in zip(*joints,strict=True)))
            cat=torch.cat(outputs)
            end.record()
            before_copy=perf_counter()
            values=cat.cpu().numpy()
            spent=perf_counter()-before_copy
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite causal Full64 field")
            out_stream.write(STATS.pack(begin.elapsed_time(h2d)*.001,h2d.elapsed_time(end)*.001,spent,perf_counter()-t,
                                     torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()))
            out_stream.write(memoryview(values).cast("B"))
            out_stream.flush()


class ResidentEvolution(Resident):
    def __init__(self,out=OUT,episode="episode-15",method="hybrid",*,uncaptured=False):
        cmd=[PYTHON,str(Path(__file__).resolve()),"--out",str(out),"--episode",episode,"--method",method]
        if uncaptured:
            cmd.append("--uncaptured")
        t=perf_counter()
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        if self.proc.stdout.read(5)!=b"ready":
            raise RuntimeError(f"SS-NAES runtime exit {self.proc.wait()}")
        self.init_s=perf_counter()-t

    def control(self,op,n=0):
        self.proc.stdin.write(HEADER.pack(n,op))
        self.proc.stdin.flush()
        if self.proc.stdout.read(5)!=b"ready":
            raise RuntimeError(f"Runtime control {op} failed")

    def reset(self,n):
        self.control(2,n)

    def clone_state(self):
        self.control(3)

    def restore_state(self):
        self.control(4)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--episode",default="episode-15")
    p.add_argument("--method",choices=("hybrid","absolute","recurrent","experts","cir","v4"),default="hybrid")
    p.add_argument("--uncaptured",action="store_true")
    args=p.parse_args()
    serve(args.out,args.episode,args.method,args.uncaptured)
