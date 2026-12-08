"""Shape, unsupported-link, and gradient checks on the coherent state readout."""

import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/research"))
from ssnaes_v2_field import DynamicCoefficient, physics  # noqa: E402


class Field(unittest.TestCase):
    def test_initialization_and_gradient_on_verified_modes(self):
        torch.manual_seed(11)
        valid=torch.zeros((2,40,64,2),dtype=torch.bool)
        valid[:,:,1,0]=True
        gain=torch.randn(valid.shape,dtype=torch.complex128)*valid
        distance=torch.full(valid.shape,10.,dtype=torch.float64)
        x=torch.rand((*valid.shape,8))
        static=torch.zeros((2,40,64,64),dtype=torch.complex64)
        f=(torch.arange(64,dtype=torch.float64)-31.5)*3e4
        inputs=(static,static,gain,distance,x,valid,distance[...,0])
        expect=physics(inputs,2.8e9,f)[0]
        for arch in ("mode","link","combined"):
            model=DynamicCoefficient(arch)
            y,_=model(inputs,2.8e9,f)
            torch.testing.assert_close(y,expect,rtol=0.,atol=0.)
            self.assertEqual(y.shape,(2,40,64,64))
            self.assertEqual(torch.count_nonzero(y[:,:,0]).item(),0)
            y.real.sum().backward()
            heads=[getattr(model,k) for k in ("mode","link") if hasattr(model,k)]
            self.assertTrue(all(torch.count_nonzero(k[-1].weight.grad)>0 for k in heads))


if __name__=="__main__":
    unittest.main()
