"""Scene-specific full-band field corrections and causal action evolution."""

import torch
from torch import nn

from ssnaes_physics import wave_phase


def sq(x):
    return x.real.square()+x.imag.square()


def features(packet, nominal, previous=None):
    # All inputs are positions, orientations and the current rigid Actor.
    # Antenna displacement already includes the exact mechanical execution.
    d = packet-nominal
    tx = d[..., :192].unflatten(-1,(64,3))[:,None,:,:]
    rot = d[...,192:384].unflatten(-1,(64,3))[:,None,:,:]
    rx = d[...,384:504].unflatten(-1,(40,3))[:,:,None,:]
    user_rot = d[...,504:624].unflatten(-1,(40,3))[:,:,None,:]
    car = d[...,624:627][:,None,None,:]
    body = d[...,627:636][:,None,None,::2]
    p = packet[...,639:640][:,None,None,:]
    grids = (tx*7.,rot*10.,rx*15.,user_rot*8.,car/8.,body,p)
    result = torch.cat([k.expand(-1,40,64,-1) for k in grids],-1)
    if previous is None:
        return result.float()
    d = packet-previous
    a = d[:,:192].unflatten(-1,(64,3))[:,None,:,:]*90.
    b = d[:,192:384].unflatten(-1,(64,3))[:,None,:,:]*60.
    c = d[:,384:504].unflatten(-1,(40,3))[:,:,None,:]*100.
    v = d[:,624:627][:,None,None,:]*4
    w = d[:,627:636][:,None,None,::2]*10.
    movement=torch.cat([k.expand(-1,40,64,-1) for k in (a,b,c,v,w)],-1)
    return result.float(),movement.float()


def feed(dims, out, hidden=40):
    net = nn.Sequential(nn.Linear(dims,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,out))
    nn.init.zeros_(net[-1].bias)
    nn.init.zeros_(net[-1].weight)
    return net


class Absolute(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = feed(21,2)
        self.rx = nn.Parameter(torch.zeros(40,4))
        self.panel = nn.Parameter(torch.zeros(16,4))
        self.shared = nn.Linear(8,2,bias=False)
        torch.nn.init.normal_(self.rx,std=.004)
        torch.nn.init.normal_(self.panel,std=.004)

    def forward(self, geometry, baseline, spatial_phase):
        table = torch.cat((self.rx[:,None].expand(-1,64,-1),
                           self.panel.repeat_interleave(4,0)[None].expand(40,-1,-1)),dim=-1)
        c = torch.view_as_complex((self.net(geometry)+self.shared(table)).tanh().contiguous())
        scale = sq(baseline).mean(-1).sqrt()
        return baseline+.35*(c*scale)[...,None]*spatial_phase


class Evolution(nn.Module):
    def __init__(self, experts=False):
        super().__init__()
        self.experts = experts
        self.net = feed(40,12 if experts else 3)

    def forward(self, x, movement, h_old, cir_old, cir_new, phase, phase_delta):
        e = h_old-cir_old
        p = sq(cir_new).mean(-1).sqrt()
        q = (e*phase.conj()).mean(-1)
        amp = p.clamp_min(5.e-7)
        feature = torch.cat((x,movement,(q.real/amp).clamp(-5.,5.)[...,None],
                             (q.imag/amp).clamp(-5.,5.)[...,None]),-1)
        shift = movement.norm(dim=-1).clamp_max(1.)
        z = self.net(feature)
        if self.experts:
            # The last two movement components encode rigid vehicle response.
            j = torch.stack((movement[...,:3].norm(dim=-1),movement[...,3:6].norm(dim=-1),
                             movement[...,6:9].norm(dim=-1),movement[...,9:].norm(dim=-1)),-1)
            w = j.square()/j.square().sum(-1,keepdim=True).clamp_min(1e-20)
            z=(w[...,None]*z.unflatten(-1,(4,3))).sum(-2)
        u = torch.view_as_complex(z[...,:2].tanh().contiguous())*.12
        keep = 1.-.06*shift*z[...,2].sigmoid()
        propagated=e*phase_delta*keep[...,None]
        innovation=(u*p*shift)[...,None]*phase
        return cir_new+propagated+innovation


def delta_scale(length, frequency):
    return wave_phase(length,frequency)


def run_field(model, absm, pack, absolute, cir, retained, los, frequencies, nominal,
              *, method, initial=None, truth=None, teacher=False):
    if method=="v4":
        return absolute
    if method=="cir":
        return cir
    if method=="absolute":
        return absm(features(pack,nominal),absolute,delta_scale(los,frequencies))
    phase=delta_scale(retained,frequencies)
    increments=delta_scale(retained[1:]-retained[:-1],frequencies)
    x,m=features(pack[1:],nominal,pack[:-1])
    prior = cir[0] if initial is None else initial
    result = [prior]
    if method=="hybrid":
        abs_out = absm(features(pack,nominal),absolute,delta_scale(los,frequencies))
    for j in range(1,len(pack)):
        previous = truth[j-1] if teacher else result[-1]
        y = model(x[j-1], m[j-1], previous,cir[j-1],cir[j],phase[j],increments[j-1])
        if method=="hybrid" and j%8==0:
            # A deterministic periodic internal correction. No new measured
            # CSI is acquired when the correction fires.
            y=.80*y+.20*abs_out[j]
        result.append(y)
    return torch.stack(result)


def fit_loss(z,y):
    error = sq(z-y).sum((1,2,3))/sq(y).sum((1,2,3)).clamp_min(2e-8)
    dh = y[1:]-y[:-1]
    e = (z[1:]-z[:-1])-dh
    delta = sq(e).sum((1,2,3))/sq(dh).sum((1,2,3)).clamp_min(5e-7)
    return error.mean()+.25*delta.mean()
