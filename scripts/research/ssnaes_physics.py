"""Evaluate initial-only plane transport and V4 absolute geometry on a device."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from dcn2_device import pose
from dcn3_mesh import Mesh, modal_mesh
from dcn4_actor import coherent_spectrum
from dcn4_city import ROOT, V3, digest, read, write_json
from dcn4_field import Field
from dcn_field import Atlas, C
from dcn_local_modal import stationary_coordinates


OUT = ROOT/"artifacts/scene_specific_action_evolution_v1"
V4 = ROOT/"artifacts/neural_wireless_environment_v4"
FC = 2.8e9


def wave_phase(length, freq):
    angle = (-2.*torch.pi/C)*(length[...,None]*FC+length[...,None]*freq)
    return torch.polar(torch.ones_like(angle),torch.remainder(angle+torch.pi,2.*torch.pi)-torch.pi).to(torch.complex64)


class PortAtlas(Atlas):
    """Anchor modes belong to actual TX ports, not panel-center slots."""
    def __init__(self, values, frequency, d):
        nn.Module.__init__(self)
        for name in ("normal","offset","material","active","moving","occupied","kind"):
            self.register_buffer(name,torch.as_tensor(values[name],device=d))
        self.carrier = FC
        self.register_buffer("offsets",torch.as_tensor(frequency,device=d,dtype=torch.float64))


class InitialCIR:
    @torch.no_grad()
    def __init__(self, initial, frequency, device, *, fused=False):
        self.planes = PortAtlas(initial,frequency,device)
        self.mesh = Mesh(V3/"actor-bvh.npz",device)
        scene = pose(torch.as_tensor(initial["initial_packet"],device=device))
        self.starts = self.planes.operands(scene,interaction=False)[:2]
        self.coefficient = torch.as_tensor(initial["coeff"],device=device)
        t = torch.as_tensor(initial["tau"],device=device)
        self.native_length=t*C
        self.fused=fused
        self.first = self.coefficient[...,None]*torch.exp(-2j*torch.pi*t[...,None]*self.planes.offsets).to(torch.complex64)
        anchors = self.planes.occupied
        self.has = anchors.any(-1)
        self.H0 = torch.as_tensor(initial["H0"],device=device)
        self.remainder = self.H0-self.bound(scene)[0][0]

    def bound(self, scene):
        gain,length,_ = self.planes.operands(scene,interaction=False)
        reference, old = self.starts
        usable = abs(reference)>1e-12
        ratio = gain/torch.where(usable,reference,1.)
        ratio = torch.where(usable,ratio,1.)
        ratio = ratio*torch.minimum(torch.ones_like(ratio.real),4./ratio.abs().clamp_min(1e-12))
        coords,t = stationary_coordinates(self.planes,scene)
        finite = (~self.planes.active|((t>1e-8)&(t<1.-1e-8))).all(-1)
        geometry = (None,None,length,None,(coords,t,None),finite)
        blocked, valid,_ = modal_mesh(self.planes,scene,geometry,self.mesh)
        active = torch.where(self.planes.kind>0,valid,self.planes.occupied & finite & ~blocked)
        if self.fused:
            tau_delta=length-old
            carrier_phase=(-2.*torch.pi/C)*tau_delta*FC
            carrier_phase=torch.remainder(carrier_phase+torch.pi,2.*torch.pi)-torch.pi
            carrier_wave=torch.polar(torch.ones_like(carrier_phase),carrier_phase)
            g=self.coefficient*carrier_wave*ratio*active
            moved=coherent_spectrum(g,self.native_length+tau_delta,0.,self.planes.offsets)
        else:
            moved = (wave_phase(length-old,self.planes.offsets)*self.first*(ratio*active)[...,None]).sum(-2).to(torch.complex64)
        return moved,length[...,0]

    def query(self, scene):
        h,l = self.bound(scene)
        relative = l-self.starts[1][...,0]
        reference = wave_phase(relative,self.planes.offsets)
        # The initial CIR retains only four explicit modes per link. Preserve
        # the complete reset field as a transported coherent remainder.
        return h+self.remainder*reference,l


class SceneBase:
    def __init__(self, out, device):
        f = read(out/"scenario-domain.json")["radio"]
        assert f["carrier_hz"]==FC and f["num_subcarriers"]==64
        self.d = device
        self.frequency = (np.arange(64,dtype=float)-31.5)*f["subcarrier_spacing_hz"]
        self.absolute = Field(V4,"v3-00",device,False,budget=32)
        checkpoint = torch.load(V4/"fit/field.pt",weights_only=True,map_location=device)
        self.absolute.scales = checkpoint["scales"]["v3-00"]["3"]

    def geometry(self, packet, anchor=None):
        physical=pose(packet)
        fields = []
        for tile in packet.split(4):
            src=pose(tile)
            fields.append(self.absolute(src,fused=True)[0])
        absolute=torch.cat(fields)
        if anchor is None:
            return absolute
        forecast=[]
        delay=[]
        for part in packet.split(4):
            h,l = anchor.query(pose(part))
            forecast.append(h)
            delay.append(l)
        ranges = (physical["tx"][:,None]-physical["rx"][:,:,None]).norm(dim=-1)
        return absolute,torch.cat(forecast),torch.cat(delay),ranges


@torch.inference_mode()
def cache(out):
    d = torch.device("cuda:0")
    base = SceneBase(out,d)
    root = out/"dataset"
    store=out/"physics"
    store.mkdir(exist_ok=True)
    for frame in sorted(root.glob("episode-*.json")):
        row = read(frame)
        label=row["id"]
        target=store/f"{label}.npz"
        index=target.with_suffix(".json")
        if index.exists():
            continue
        t=perf_counter()
        packed=root/row["source"]
        anchor=root/row["anchor"]
        assert digest(packed)==row["source_sha256"] and digest(anchor)==row["initial_anchor_sha256"]
        with np.load(packed,allow_pickle=False) as n,np.load(anchor,allow_pickle=False) as h:
            x=torch.as_tensor(n["packet"],device=d)
            assert np.array_equal(n["f"],base.frequency)
            cir=InitialCIR(h,base.frequency,d)
            forecasts=base.geometry(x,cir)
            start_true=h["H0"]
            reset=forecasts[1][0].cpu().numpy()
            reset_abs_error=float(abs(reset-start_true).max())
            np.testing.assert_allclose(reset,start_true,atol=2e-9,rtol=1e-5)
            np.savez_compressed(target,**{k:a.cpu().numpy() for k,a in zip(("absolute","cir","selected_length","los_length"),forecasts,strict=True)})
        write_json(index,dict(id=label,split=row["split"],sha256=digest(target),
                               anchor_sha256=digest(anchor),reset_abs_error=reset_abs_error,wall_s=perf_counter()-t))
        print(label,round(perf_counter()-t,3),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    cache(p.parse_args().out)
