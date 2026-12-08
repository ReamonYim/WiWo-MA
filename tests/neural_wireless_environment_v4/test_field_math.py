"""Regression tests for finite Actor hits and receiver-coordinate coefficients."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/research"))

from dcn4_actor import solve_finite, spectrum  # noqa: E402
from dcn4_field import coordinate_binding, interpolate  # noqa: E402


class PhysicsMath(unittest.TestCase):
    def test_stationary_point_crosses_finite_edge(self):
        dtype = torch.float64
        face = torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]], dtype=dtype)
        n = torch.tensor([0.,0.,1.], dtype=dtype)
        tx = torch.tensor([-.5,.25,1.], dtype=dtype)
        rx = torch.tensor([[1.,.25,1.],[4.,.25,1.],[1.,.25,-1.]], dtype=dtype)
        result = solve_finite(tx, rx, face, n)
        torch.testing.assert_close(result.point[0], torch.tensor([.25,.25,0.], dtype=dtype))
        self.assertEqual(result.image_valid.tolist(), [True, True, False])
        self.assertEqual(result.inside[:2].tolist(), [True, False])

    def test_phase_is_applied_once_and_readout_is_complex64(self):
        start = torch.tensor([2.31, 107.], dtype=torch.float64)
        gain = torch.tensor([1+2j, 2-1j], dtype=torch.complex128)
        offsets = torch.tensor([-3e4, 0., 3e4], dtype=torch.float64)
        actual = spectrum(gain, start, 2.8e9, offsets)
        reference = gain[:, None]*torch.exp(-2j*torch.pi*start[:, None]*(2.8e9+offsets)/299792458.)
        self.assertEqual(actual.dtype, torch.complex64)
        torch.testing.assert_close(actual, reference.to(actual.dtype), rtol=1e-6, atol=1e-6)

    def test_coordinate_not_user_row_binds_output(self):
        coords = torch.tensor([[0.,0.,0.],[.015,0.,0.],[2.,0.,0.]], dtype=torch.float64)
        y = torch.tensor([[1+1j],[1-1j],[2+0j]], dtype=torch.complex64)
        indices = torch.tensor([2,0,1])
        rx = torch.tensor([[1.99,0.,0.],[.01,0.,0.],[9.,0.,0.]], dtype=torch.float64)
        returned = coordinate_binding(rx, coords)
        shifted = coordinate_binding(rx, coords[indices])
        torch.testing.assert_close(returned, indices[shifted])
        response = interpolate(rx, coords, y)
        self.assertEqual(response.dtype, torch.complex64)
        torch.testing.assert_close(response, interpolate(rx, coords[indices], y[indices]))
        torch.testing.assert_close(response[-1], torch.ones(1,dtype=response.dtype))


if __name__ == "__main__":
    unittest.main()
