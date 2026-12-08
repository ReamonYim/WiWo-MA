"""Phase and frame convention regression, runnable in the existing Torch env."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/research"))

from dcn_field import Atlas, C, antenna, box_blocked, compose  # noqa: E402


def setup(planes=(), local=False):
    n = len(planes)
    k = torch.zeros((1, 1, 1, 3, 3), dtype=torch.float64)
    d = torch.zeros((1, 1, 1, 3), dtype=torch.float64)
    for i, (normal, offset) in enumerate(planes):
        k[0, 0, 0, i] = torch.tensor(normal)
        d[0, 0, 0, i] = offset
    active = torch.arange(3).reshape(1,1,1,-1) < n
    return Atlas(dict(normal=k, offset=d, material=torch.tensor([3.8, .1, .1, 0.], dtype=torch.float64)
                      .expand(1,1,1,3,4), active=active, moving=active & local,
                      occupied=torch.ones(1,1,1,dtype=torch.bool),
                      kind=torch.full((1,1,1),int(local))), 2.8e9,
                 [-30000., 0., 30000.])


def pose():
    unit = torch.eye(3, dtype=torch.float64)
    return dict(tx=torch.tensor([[[0.,1.,0.]]],dtype=torch.float64).expand(-1,4,-1),
                rx=torch.tensor([[[0.,-1.,0.]]],dtype=torch.float64),
                tx_r=unit.expand(1,4,3,3),rx_r=unit.expand(1,1,3,3),
                actor_c=torch.zeros(1,3,dtype=torch.float64),actor_r=unit[None],
                half=torch.tensor([[.4,.4,.4]],dtype=torch.float64),
                present=torch.tensor([False]))


class FieldTest(unittest.TestCase):
    def test_los_phase_and_amplitude(self):
        atlas = setup()
        state = pose()
        wave, gain, length, _ = atlas.kernel(state)
        self.assertTrue((length == 2.).all())
        direction = torch.tensor([0.,-1.,0.],dtype=torch.float64)
        pattern = (antenna(state["tx_r"][0,0],direction,True)
                   * antenna(state["rx_r"][0,0],-direction,False)).sum()
        truth = pattern * C / (4*torch.pi*atlas.carrier*2.) * (
            -2j*torch.pi*2*(atlas.carrier+atlas.offsets)/C).exp()
        torch.testing.assert_close(wave[0,0,0,0],truth,rtol=1e-12,atol=1e-12)
        self.assertTrue(torch.isfinite(gain).all())

    def test_three_affine_reflections_and_delay(self):
        model = setup([([1,0,0],3),([0,1,0],4),([1,0,0],-2)])
        _, _, length, _ = model.kernel(pose())
        image_tx = torch.tensor([-10.,7.,0.],dtype=torch.float64)
        native = torch.linalg.vector_norm(image_tx - pose()["rx"][0,0])
        torch.testing.assert_close(length[0,0,0,0],native)
        frequencies = model.phase(length)
        torch.testing.assert_close(model.phase(length,model.offsets[::2]),frequencies[...,::2])

    def test_rigid_actor_plane(self):
        model = setup([([1,0,0],0.)],local=True)
        s = pose()
        s["present"][:] = True
        s["actor_c"][:] = torch.tensor([[3.,0.,0.]])
        wave, _, length, _ = model.kernel(s)
        torch.testing.assert_close(length[0,0,0,0],torch.tensor(40.,dtype=torch.float64).sqrt())
        self.assertTrue(torch.isfinite(wave).all())
        s["present"][:] = False
        wave, _, _, _ = model.kernel(s)
        self.assertEqual(int(wave.count_nonzero()),0)

    def test_visibility_and_action_independence(self):
        atlas = setup()
        s = pose()
        s["present"][:] = True
        self.assertTrue(bool(box_blocked(s["tx"][:,:1],s["rx"],s).item()))
        invalid = atlas.kernel(s)[0]
        self.assertEqual(int(invalid.count_nonzero()),0)
        s["present"][:] = False
        one = atlas.kernel(s)[0]
        bank = {key:torch.cat([value,value.clone()]) for key,value in s.items()}
        bank["tx"][1] += .002
        all_fields = atlas.kernel(bank)[0]
        torch.testing.assert_close(all_fields[:1],one)
        self.assertGreater(float((all_fields[:1]-all_fields[1:]).abs().max()),0.)
        self.assertEqual(compose(all_fields,torch.ones_like(all_fields[...,0])).shape,(2,1,4,3))


if __name__=="__main__":
    unittest.main()
