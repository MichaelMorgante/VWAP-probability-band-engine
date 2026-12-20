import unittest
from datetime import date
import numpy as np

from src.adaptive_path_release import PathRelease,path_at


def fixture():
    # Same five paths at every barrier, a valid nested synthetic example.
    x=np.array([[-4,-3,-5],[4,3,-4],[0,0,0],[0,2,4],[0,0,0]],float)
    e=np.array([[0,0,2,10,1,0,1,0],
                [2,0,1,15,0,1,1,1],
                [1,1,0,np.nan,0,0,0,0],
                [1,2,1,300,0,0,0,1],
                [1,1,3,60,0,0,1,1]],float)
    return PathRelease(date(2025,4,3),date(2025,4,2),2,"fixture",x,np.repeat(e[:,None,:],4,axis=1))


class ReleaseTests(unittest.TestCase):
    def test_immutable_earlier_release(self):
        r=fixture()
        self.assertIsNone(path_at(date(2025,4,2),(r,)))
        self.assertIs(path_at(date(2025,4,3),(r,)),r)
        self.assertIsNone(path_at(date(2026,1,1),(r,)))
        with self.assertRaises(ValueError):
            r.endpoints.setflags(write=True)
        self.assertEqual(r.training_paths,5)
        np.testing.assert_equal(r.atoms_at(300),[-3,3,0,2,0])
        self.assertAlmostEqual(r.normal_sd(300),np.sqrt(22/5))