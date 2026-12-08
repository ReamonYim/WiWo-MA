"""Small shared neural operators and explicit adjoints for CPU-only training."""
from pathlib import Path
import json

import numpy as np

from .wave import coherent

KIND = ("direct","geo_direct","physical","ac_nes","surface","no_los","no_wave",
        "no_material","no_rotation","unpaired","fixed_depth2")


class Network:
    def __init__(self,sizes,seed):
        rng = np.random.default_rng(seed)
        self.weights = [rng.normal(0,np.sqrt(2/(a+b)),(a,b)) for a,b in zip(sizes,sizes[1:])]
        self.biases = [np.zeros(n) for n in sizes[1:]]
        self.parameters = [*self.weights,*self.biases]
        self.moment = [np.zeros_like(x) for x in self.parameters]
        self.variance = [np.zeros_like(x) for x in self.parameters]
        self.updates = 0

    def forward(self,x):
        activations = [x]
        for i,(weight,bias) in enumerate(zip(self.weights,self.biases)):
            x = x@weight+bias
            if i < len(self.weights)-1:
                x = np.tanh(x)
            activations.append(x)
        return x,activations

    def update(self,cache,error,lr):
        grads_w,grads_b = [],[]
        for layer in reversed(range(len(self.weights))):
            grads_w.append(cache[layer].T@error)
            grads_b.append(error.sum(0))
            if layer:
                error = (error@self.weights[layer].T)*(1-cache[layer]**2)
        grads = [*reversed(grads_w),*reversed(grads_b)]
        norm = np.sqrt(sum(np.sum(g*g) for g in grads))
        self.updates += 1
        for val,m,v,g in zip(self.parameters,self.moment,self.variance,grads):
            g = g/max(1.,norm/5)
            m[:] = .9*m+.1*g
            v[:] = .999*v+.001*g*g
            val -= lr*(m/(1-.9**self.updates))/(np.sqrt(v/(1-.999**self.updates))+1e-8)


def strongest(values, number=4):
    """Fixed-size and validity-masked geometry features for the direct head."""
    *batch,links,slots = values["orders"].shape
    if slots < number+1:
        raise ValueError("Padded candidate slots are required")
    ranking = np.argsort(-abs(values["gains"][...,1:]),axis=-1,kind="stable")[...,:number]+1
    features = np.take_along_axis(values["interactions"],ranking[...,None],axis=-2)
    gains = np.take_along_axis(values["gains"],ranking,axis=-1)
    active = abs(gains)>0
    return (features*active[...,None]).reshape(*batch,links,number*features.shape[-1])


class ChannelModel:
    def __init__(self,kind,inputs,nfreq,width=64,seed=7,scale=1.):
        if kind not in KIND:
            raise ValueError(f"Unknown model {kind}")
        self.kind, self.inputs, self.nfreq, self.width, self.scale = kind,inputs,nfreq,width,float(scale)
        outputs = 2 if self.wave else 2*nfreq
        self.network = None if kind in ("physical","fixed_depth2") else Network([inputs,width,width,outputs],seed)
        if self.wave:
            self.network.weights[-1] *= .01

    @property
    def wave(self):
        return self.kind in ("ac_nes","surface","no_los","no_material","no_rotation","unpaired")

    @property
    def parameter_count(self):
        return 0 if self.network is None else sum(x.size for x in self.network.parameters)

    def features(self,values):
        features = values["features"]
        if self.wave:
            # Interaction weights vary with endpoint, direction and the actual
            # candidate surface. No labels or path coefficients enter the MLP.
            copies = np.broadcast_to(features[...,None,:],(*values["orders"].shape,features.shape[-1]))
            return np.concatenate((copies,values["interactions"]),axis=-1)
        if self.kind in ("geo_direct","no_wave"):
            return np.concatenate((features,strongest(values)),axis=-1)
        return features

    def forward(self,values):
        basis, orders = values["basis"], values["orders"]
        analytic_mask = (orders>=0)&(orders<=(2 if self.kind=="fixed_depth2" else 1))
        if self.kind=="no_los":
            analytic_mask &= orders!=0
        analytic = coherent(analytic_mask,basis) if self.kind in ("physical","fixed_depth2") or self.wave else None
        if self.kind in ("physical","fixed_depth2"):
            return analytic/self.scale,None
        x = self.features(values)
        output,cache = self.network.forward(x.reshape(-1,x.shape[-1]))
        output = output.reshape((*x.shape[:-1],-1))
        if not self.wave:
            return output[...,:self.nfreq]+1j*output[...,self.nfreq:],(cache,None)
        # B1 learns complex transport on higher-order geometric paths.
        # The limited surface variant also learns local corrections on exact
        # first-bounce surface interactions before running the same propagator.
        enabled = (orders>=1 if self.kind=="surface" else orders>=2)
        enabled &= (np.abs(values["gains"])>0)
        weights = (output[...,0]+1j*output[...,1])*enabled
        return (analytic+coherent(weights,basis))/self.scale,(cache,basis*enabled[...,None]/self.scale)

    def train_batch(self,values,target,*,pair_weight,delta_floor,lr):
        guess,(cache,basis) = self.forward(values)
        absolute_error = guess-target
        power = np.sum(abs(target)**2,axis=(-2,-1),keepdims=True)
        power = np.maximum(power,1e-6)
        error = 2*absolute_error/power/np.prod(power.shape[:2])
        abs_loss = float(np.mean(np.sum(abs(absolute_error)**2,axis=(-2,-1),keepdims=True)/power))
        delta = target[:,1:]-target[:,:1]
        delta_error = (guess[:,1:]-guess[:,:1])-delta
        delta_power = np.sum(abs(delta)**2,axis=(-2,-1),keepdims=True)
        denominator = np.maximum(delta_power,delta_floor*power[:,:1])
        combined = 2*pair_weight*delta_error/denominator/(delta.shape[0]*delta.shape[1])
        error[:,1:] += combined
        error[:,:1] -= combined.sum(axis=1,keepdims=True)
        delta_loss = float(np.mean(np.sum(abs(delta_error)**2,axis=(-2,-1),keepdims=True)/denominator))
        if basis is None:
            gradient = np.concatenate((error.real,error.imag),axis=-1)
        else:
            adjoint = np.sum(error[...,None,:]*basis.conj(),axis=-1)
            gradient = np.stack((adjoint.real,adjoint.imag),axis=-1)
        self.network.update(cache,gradient.reshape(-1,gradient.shape[-1]),lr)
        return abs_loss,delta_loss

    def save(self,path,metadata):
        path = Path(path)
        header = dict(format_version=1,kind=self.kind,inputs=self.inputs,nfreq=self.nfreq,
                      width=self.width,scale=self.scale,metadata=metadata)
        parameters = self.network.parameters if self.network else []
        np.savez_compressed(path,header=json.dumps(header),**{f"p{i}":p for i,p in enumerate(parameters)})

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            header = json.loads(f["header"].item())
            if header.pop("format_version")!=1:
                raise ValueError("Unsupported checkpoint version")
            metadata = header.pop("metadata")
            model = cls(**header)
            if model.network:
                for i,destination in enumerate(model.network.parameters):
                    source = f[f"p{i}"]
                    if source.shape!=destination.shape or not np.isfinite(source).all():
                        raise ValueError("Invalid checkpoint tensor")
                    destination[:] = source
        return model,metadata


def pack(prepared,basis):
    """Pad candidate counts for whole-state and paired minibatches."""
    slots = max(5,max(p.orders.shape[1] for p in prepared))
    links = len(prepared[0].features)
    count = len(prepared)
    features = np.stack([p.features for p in prepared])
    gains = np.zeros((count,links,slots),complex)
    orders = np.full((count,links,slots),-1,dtype=int)
    responses = np.zeros((count,links,slots,basis[0].shape[-1]),complex)
    interaction = np.zeros((count,links,slots,prepared[0].interactions.shape[-1]))
    for i,(p,b) in enumerate(zip(prepared,basis)):
        n = p.orders.shape[1]
        gains[i,:,:n],orders[i,:,:n],responses[i,:,:n],interaction[i,:,:n] = p.gains,p.orders,b,p.interactions
    return dict(features=features,orders=orders,basis=responses,interactions=interaction,gains=gains)
