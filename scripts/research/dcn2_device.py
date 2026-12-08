"""Resident physical fields with a compact binary pose and observation transport."""

import argparse
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter

import numpy as np

HEADER=struct.Struct("!QB")
STATS=struct.Struct("!ddddqq")
WIDTH=640  # Four endpoint arrays, a rigid vehicle transform, its size and presence.
PYTHON="/root/anaconda3/envs/pointnet_gpu/bin/python"


def rotation(angles):
    import torch

    z,y,x=angles.unbind(-1)
    cz,sz=z.cos(),z.sin()
    cy,sy=y.cos(),y.sin()
    cx,sx=x.cos(),x.sin()
    return torch.stack((cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx,
                        sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx,
                        -sy,cy*sx,cy*cx),-1).reshape(*angles.shape[:-1],3,3)


def pose(t):
    assert t.shape[-1]==WIDTH
    n=len(t)
    return dict(tx=t[:,:192].reshape(n,64,3),tx_r=rotation(t[:,192:384].reshape(n,64,3)),
                rx=t[:,384:504].reshape(n,40,3),rx_r=rotation(t[:,504:624].reshape(n,40,3)),
                actor_c=t[:,624:627],actor_r=t[:,627:636].reshape(n,3,3),
                half=t[:,636:639],present=t[:,639]!=0)


def serve(pack, checkpoint, site, version, graphs):
    import json
    import torch

    from dcn_cuda_graph import CapturedField
    from dcn_fit import forecast, rate, runtime_load, take

    torch.set_num_threads(1)
    d=torch.device("cuda:0")
    torch.empty((),device=d)
    if version==1:
        atlas,net,ck=runtime_load(pack,checkpoint,d)

        def predict(x):
            return forecast(atlas,net,x,ck["cal"],ck["protocol"]["kind"],ck["dynamic"])[0]
    else:
        from dcn2_fit import Field,geometry,load_atlas
        manifest=json.loads((pack/"manifest.json").read_text())
        from dcn_fit import sha
        assert sha(checkpoint)==json.loads((checkpoint.parent/"fit.json").read_text())["checkpoint_sha256"]
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ck=torch.load(checkpoint,map_location=d,weights_only=True)
        assert ck["spec"]["dataset"]==sha(pack/"manifest.json")
        k=ck["spec"]["kind"]
        with np.load(pack/manifest["groups"][0]["file"]) as f:
            offsets=f["offsets"]
        atlas=load_atlas(pack,manifest,site,ck["spec"]["count"],offsets,d)
        net=Field(k).to(d).eval()
        net.load_state_dict(ck["weights"])

        def predict(x):
            return net(atlas,x,geometry(atlas,x),ck["cal"][site])[0]

    prepared={}
    stdout,stdin=sys.stdout.buffer,sys.stdin.buffer
    stdout.write(b"ready")
    stdout.flush()
    with torch.inference_mode():
        while data:=stdin.read(HEADER.size):
            n,full=HEADER.unpack(data)
            incoming=np.frombuffer(stdin.read(n*WIDTH*8),dtype=np.float64).reshape(n,WIDTH).copy()
            start=perf_counter()
            data=pose(torch.from_numpy(incoming).to(d))
            torch.cuda.synchronize()
            geo=perf_counter()-start
            start=perf_counter()
            fields=[]
            for i in range(0,n,8):
                chunk=take(data,slice(i,i+8))
                if graphs:
                    cnt=len(chunk["tx"])
                    if cnt not in prepared:
                        prepared[cnt]=CapturedField(predict,chunk)
                    fields.append(prepared[cnt].run(chunk))
                else:
                    fields.append(predict(chunk))
            h=torch.cat(fields)
            if h.shape!=(n,40,64,64) or not torch.isfinite(h).all():
                raise RuntimeError("Invalid full-resolution GPU propagation")
            torch.cuda.synchronize()
            wave=perf_counter()-start
            start=perf_counter()
            if full:
                gpu=h
            else:
                obs=h[:,:,:4,::8].contiguous().view(n,-1)
                reward=rate(h,h).sum(-1)[:,None].to(torch.complex64)
                gpu=torch.cat((reward,obs),1)
            torch.cuda.synchronize()
            observe=perf_counter()-start
            start=perf_counter()
            output=gpu.cpu().numpy()
            copy=perf_counter()-start
            stdout.write(STATS.pack(geo,wave,observe,copy,torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()))
            stdout.write(memoryview(output).cast("B"))
            stdout.flush()


class Device:
    def __init__(self,pack,checkpoint,*,site="v3-00",version=1,graphs=True):
        cmd=[PYTHON,str(Path(__file__).resolve()),"--pack",str(pack),"--checkpoint",str(checkpoint),
             "--site",site,"--version",str(version)]
        if graphs:
            cmd.append("--graphs")
        started=perf_counter()
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        if self.proc.stdout.read(5)!=b"ready":
            raise RuntimeError(f"GPU environment worker did not start ({self.proc.wait()})")
        self.init_s=perf_counter()-started

    def __enter__(self):
        return self

    def __exit__(self,kind,*_):
        self.proc.stdin.close()
        if self.proc.wait() and kind is None:
            raise RuntimeError("GPU environment worker failed during shutdown")

    def query(self, packet, full=False):
        if packet.shape[1:]!=(WIDTH,) or packet.dtype!=np.float64:
            raise ValueError("Invalid endpoint packet")
        n=len(packet)
        started=perf_counter()
        self.proc.stdin.write(HEADER.pack(n,full))
        self.proc.stdin.write(memoryview(packet).cast("B"))
        self.proc.stdin.flush()
        values=STATS.unpack(self.proc.stdout.read(STATS.size))
        shape=(n,40,64,64) if full else (n,1+40*4*8)
        raw=self.proc.stdout.read(int(np.prod(shape))*8)
        array=np.frombuffer(raw,dtype=np.complex64).reshape(shape)
        self.last=dict(zip(("H2D_geometry_s","field_s","observation_reward_s","D2H_s","allocated","reserved"),values,strict=True))
        self.last["whole_transport_s"]=perf_counter()-started
        return array


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--version",type=int,choices=(1,2),default=1)
    p.add_argument("--site",default="v3-00")
    p.add_argument("--graphs",action="store_true")
    a=p.parse_args()
    serve(a.pack,a.checkpoint,a.site,a.version,a.graphs)
