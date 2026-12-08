"""Regression of the binary pose decoding and a degenerate frozen span."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/research"))

from dcn2_device import pose  # noqa: E402
from dcn2_oracle import spectral_oracle  # noqa: E402


class Math(unittest.TestCase):
    def test_pose_endpoint_dimensions_and_axis_convention(self):
        packet=torch.zeros((2,640),dtype=torch.float64)
        packet[:,627:636]=torch.eye(3).flatten()
        packet[1,192]=torch.pi/2
        packet[1,639]=1.
        output=pose(packet)
        self.assertEqual(output["rx_r"].shape,(2,40,3,3))
        self.assertEqual(output["tx_r"].shape,(2,64,3,3))
        target=torch.tensor([0.,1.,0.],dtype=torch.float64)
        torch.testing.assert_close(output["tx_r"][1,0,:,0],target,atol=1e-15,rtol=0)
        self.assertEqual(output["present"].tolist(),[False,True])

    def test_degenerate_modal_basis_does_not_label_inverse_coefficient(self):
        p=torch.tensor([1.,1j,-1.,-1j],dtype=torch.complex128)
        k=torch.stack((p,2*p,0*p))
        q=torch.tensor([1.5-3j,1.4j,0.],dtype=torch.complex128)
        y=q @ k
        fit,_,_,_,keep=spectral_oracle(k,y,torch.zeros_like(q))
        self.assertEqual(int(keep.sum()),1)
        torch.testing.assert_close(fit,y,atol=1e-12,rtol=0)


if __name__=="__main__":
    unittest.main()
