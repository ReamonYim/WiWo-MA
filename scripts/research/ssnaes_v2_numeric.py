"""Compare controlled CIR arithmetic paths against a complex128 spectral reference."""

import argparse
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from dcn2_device import pose
from dcn3_mesh import modal_mesh
from dcn4_actor import coherent_spectrum
from dcn4_city import read, write_json
from dcn_fit import rate
from dcn_local_modal import stationary_coordinates
from ssnaes_physics import InitialCIR, wave_phase
from ssnaes_v2_common import OLD, OUT

C=299792458.


@triton.jit
def _precise(G, L, F, Y, M:tl.constexpr, N:tl.constexpr, TILE:tl.constexpr, FC:tl.constexpr):
    link = tl.program_id(0)
    k = tl.arange(0,TILE)
    n = tl.arange(0,N)
    i = link*M+k
    re = tl.load(G+2*i,k<M,0.).to(tl.float64)
    im = tl.load(G+2*i+1,k<M,0.).to(tl.float64)
    enable = (re!=0.) | (im!=0.)
    if tl.sum(enable.to(tl.int32),axis=0)>0:
        length=tl.load(L+i,enable,0.).to(tl.float64)
        hz=tl.load(F+n).to(tl.float64)
        phase=(-2.*3.141592653589793/299792458.)*(length[None,:]*FC+length[None,:]*hz[:,None])
        phase=phase+3.141592653589793
        phase=phase-tl.floor(phase/(2.*3.141592653589793))*(2.*3.141592653589793)-3.141592653589793
        p,q=libdevice.cos(phase),libdevice.sin(phase)
        real=tl.sum(re[None,:]*p-im[None,:]*q,axis=1)
        imag=tl.sum(im[None,:]*p+re[None,:]*q,axis=1)
    else:
        real=tl.full((N,),0.,tl.float64)
        imag=tl.full((N,),0.,tl.float64)
    j=2*(link*N+n)
    tl.store(Y+j,real)
    tl.store(Y+j+1,imag)


def precise_spectrum(gain,length,carrier,f):
    if gain.device.type!="cuda":
        return dense(gain,length,carrier,f).sum(-2).to(torch.complex64)
    m,n = gain.shape[-1],len(f)
    assert m>0 and n==64
    ret=torch.empty((*gain.shape[:-1],n),device=gain.device,dtype=torch.complex64)
    g=torch.view_as_real(gain.resolve_conj().contiguous())
    _precise[(gain.numel()//m,)](g,length.contiguous(),f,torch.view_as_real(ret),m,n,
                         triton.next_power_of_2(m),carrier,enable_fp_fusion=False)
    return ret


def phasor(a):
    a=torch.remainder(a+torch.pi,2.*torch.pi)-torch.pi
    return torch.polar(torch.ones_like(a),a)


def dense(gain,length,carrier,f):
    a=(-2.*torch.pi/C)*(length[...,None]*carrier+length[...,None]*f)
    return gain[...,None].to(torch.complex128)*phasor(a)


def errors(a,b):
    d=(a-b).abs()
    return dict(maximum=float(d.max()),relative_nmse=float(d.square().sum()/b.abs().square().sum()))


def cir_operands(anchor,s):
    g,length,_=anchor.planes.operands(s,interaction=False)
    initial, old=anchor.starts
    usable=abs(initial)>1e-12
    ratio=g/torch.where(usable,initial,1.)
    ratio=torch.where(usable,ratio,1.)
    ratio=ratio*torch.minimum(torch.ones_like(ratio.real),4./ratio.abs().clamp_min(1e-12))
    coords,t=stationary_coordinates(anchor.planes,s)
    finite=(~anchor.planes.active|((t>1e-8)&(t<1.-1e-8))).all(-1)
    blocked,valid,_=modal_mesh(anchor.planes,s,(None,None,length,None,(coords,t,None),finite),anchor.mesh)
    active=torch.where(anchor.planes.kind>0,valid,anchor.planes.occupied & finite & ~blocked)
    return ratio*active,length-old


def timed(func,reps=60):
    for _ in range(8):
        func()
    torch.cuda.synchronize()
    ms=[]
    for _ in range(reps):
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        func()
        b.record()
        b.synchronize()
        ms.append(a.elapsed_time(b))
    return dict(median=np.median(ms),p95=np.quantile(ms,.95),repetitions=reps)


@torch.inference_mode()
def perform(out):
    target=out/"numeric-v2.json"
    if target.exists():
        return
    conf=read(OLD/"scenario-domain.json")["radio"]
    fc=conf["carrier_hz"]
    f=(np.arange(64,dtype=np.float64)-31.5)*conf["subcarrier_spacing_hz"]
    d=torch.device("cuda:0")
    ff=torch.as_tensor(f,device=d)
    label="episode-15"
    with np.load(OLD/"dataset"/f"{label}-anchor.npz",allow_pickle=False) as x:
        old=InitialCIR(x,f,d)
        fused=InitialCIR(x,f,d,fused=True)
    with np.load(OLD/"dataset"/f"{label}.npz",allow_pickle=False) as x:
        packet=torch.as_tensor(x["packet"][:25],device=d)
    s=pose(packet)
    ratio,dl=cir_operands(old,s)
    g=old.coefficient*ratio*phasor((-2.*torch.pi/C)*dl*fc)
    length=old.native_length+dl
    b=dense(g,length,0.,ff)
    base=b.sum(-2).to(torch.complex64)
    term_round=b.to(torch.complex64)
    single_cast=term_round.sum(-2)
    tree=(term_round[...,0,:]+term_round[...,1,:])+(term_round[...,2,:]+term_round[...,3,:])
    v1f=coherent_spectrum(g,length,0.,ff)
    v2=precise_spectrum(g,length,0.,ff)
    original=old.bound(s)[0]
    wrapped=(wave_phase(dl,ff)*old.first*ratio[...,None]).sum(-2).to(torch.complex64)
    torch.testing.assert_close(wrapped,original,atol=0.,rtol=0.)
    joined_dense=dense(old.coefficient*ratio,length,0.,ff)*phasor((-2.*torch.pi/C)*dl[...,None]*fc)
    legacy_gpu=fused.query(s)[0]
    legacy_cache=old.query(s)[0]
    # Every arithmetic path receives the same geometry and anchor. Re-anchor
    # the coherent remainder with each path's own initial contribution.
    transport=wave_phase((dl[...,0]),ff)
    stable=v2+(old.H0-v2[:1])*transport
    gold=base+(old.H0-base[:1])*transport
    rr=rate(gold,gold).sum(-1)
    report=dict(device=torch.cuda.get_device_name(d),
        full_field=dict(v1_fused_vs_offline=errors(legacy_gpu,legacy_cache),
                        V2_vs_matched_reference=errors(stable,gold),original_gate=2e-9,
                        original_difference_reproduced=bool((legacy_gpu-legacy_cache).abs().max()>2e-9)),
        fixed_operands=dict(legacy_demodulation=errors(original,base),unrounded_joint_phase=errors(joined_dense.sum(-2),base),
                            round_each_mode=errors(single_cast,base),sum_tree_only=errors(single_cast,tree),
                            legacy_fused=errors(v1f,base),precise_fused=errors(v2,base)),
        communication=dict(V1_same_channel_MRT_max_abs=float((rate(legacy_cache,legacy_gpu).sum(-1)-
                            rate(legacy_cache,legacy_cache).sum(-1)).abs().max()),
                           V2_matched_reference_MRT_max_abs=float((rate(gold,stable).sum(-1)-rr).abs().max())),
        spectrum_only_ms=dict(v1=timed(lambda:coherent_spectrum(g[:1],length[:1],0.,ff)),
                              V2=timed(lambda:precise_spectrum(g[:1],length[:1],0.,ff))),
        scope="Real 25 Full64 endpoints; fixed mode operands isolate casting and accumulation. Total phase/readout only; no native calls.")
    write_json(target,report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    perform(p.parse_args().out)
