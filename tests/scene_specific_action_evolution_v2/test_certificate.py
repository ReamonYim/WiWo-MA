"""Regression tests for the raw/certified coherent energy partition."""

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/research"))
from ssnaes_v2_certify import assess, event_increment  # noqa: E402


class Certificate(unittest.TestCase):
    def test_matched_records_never_disappear_from_accounting(self):
        key=((0,0,0), (("nwt_vehicle_test",7,1),))
        unmatched=((0,0,0), (("nwt_vehicle_other",2,1),))
        empty=np.zeros(3)
        found={key:dict(positions=np.zeros((3,3)),length=0.)}
        y=np.array([[[5.+1j]]])
        verified=np.array([1.+0j])
        samples={
            key: [(np.array([empty]),0.,1.,empty,empty),(np.array([empty]),0.,2.,empty,empty)],
            unmatched: [(np.array([empty]),0.,2.+1j,empty,empty)]
        }
        row,raw,unknown,_=assess(y,samples,{key:(3,0,0,verified)},found,{key:key},np.zeros(1))
        np.testing.assert_array_equal(row.sum(0),y-verified)
        np.testing.assert_array_equal(raw.sum(0),y)
        self.assertEqual(row[0,0,0,0],2.)
        self.assertTrue(unknown[1,0,0])

    def test_birth_death_are_complex_deltas(self):
        old={"stable":(0,0,0,np.array([1+1j])),"death":(3,0,0,np.array([2-4j]))}
        new={"stable":(0,0,0,np.array([2-1j])),"birth":(3,0,0,np.array([3+5j]))}
        term=event_increment(old,new,(1,1,1))
        np.testing.assert_array_equal(term[:,0,0,0],[1-2j,3+5j,-2+4j])
        self.assertEqual(term.sum(),2+7j)


if __name__=="__main__":
    unittest.main()
