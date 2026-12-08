"""Causal prefix and no-motion regressions at Full64 tensor dimensions."""

import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/research"))
from ssnaes_model import Absolute, Evolution, features, run_field  # noqa: E402


class OperatorChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.pack=torch.zeros(5,640,dtype=torch.float64)
        self.base=torch.randn(5,40,64,64,dtype=torch.complex64)*2e-4
        self.length=torch.ones(5,40,64,dtype=torch.float64)
        self.f=(torch.arange(64,dtype=torch.float64)-31.5)*3e4

    def test_no_motion_retains_propagated_state(self):
        current=self.base[0]
        old=self.base[1]
        phase=torch.ones_like(old)
        x,m=features(self.pack[1:],self.pack[:1],self.pack[:-1])
        for mode in (False,True):
            network=Evolution(experts=mode)
            got=network(x[0],m[0],old,current,current,phase,phase)
            torch.testing.assert_close(got,old,atol=2e-10,rtol=1e-6)

    def test_future_packets_do_not_change_causal_prefix(self):
        kwargs=dict(method="hybrid",initial=self.base[0])
        evolve,absolute=Evolution(),Absolute()
        f=lambda x,y:run_field(evolve,absolute,x,self.base,y,self.length,self.length,self.f,self.pack[:1],**kwargs)
        a=f(self.pack,self.base)
        x=self.pack.clone()
        x[-2:,:192]+=.001
        cir=self.base.clone()
        cir[-2:]*=1.2
        b=f(x,cir)
        torch.testing.assert_close(a[:3],b[:3],atol=0,rtol=0)
        self.assertTrue(torch.equal(a[0],self.base[0]))
        self.assertEqual(a.shape,torch.Size([5,40,64,64]))


if __name__=="__main__":
    unittest.main()
