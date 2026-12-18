import unittest
import numpy as np

from src.dynamic_distribution import Empirical, Gaussian, Mixture
from src.price_probability import PriceDistribution


class RawAtomTests(unittest.TestCase):
    def test_raw_atoms_preserve_scale_and_ties(self):
        x=Empirical.from_atoms([1,1,4])
        law=PriceDistribution(100,2,x)
        self.assertEqual(x.mean,2)
        self.assertEqual(x.variance,2)
        self.assertEqual(law.cdf(102),2/3)
        self.assertEqual(law.cdf_left(102),0)
        self.assertEqual(law.sf_inclusive(102),1)
        self.assertEqual(law.sf(102),1/3)
        self.assertEqual(law.ppf(2/3),102)
        np.testing.assert_allclose(law.partition_masses((102,108)),(2/3,1/3,0))
        with self.assertRaises(ValueError):
            x.sample.setflags(write=True)
        with self.assertRaises(AttributeError):
            x.sample=np.array([1])
        with self.assertRaises(TypeError):
            Mixture([Gaussian(),x],[.5,.5])

    def test_constant_and_legacy_standardisation(self):
        x=Empirical.from_atoms([7])
        self.assertEqual(float(x.ppf(.01)),7)
        old=Empirical([1,1,4])
        self.assertAlmostEqual(old.sample.mean(),0)
        self.assertAlmostEqual(old.sample.var(),1)
        with self.assertRaises(ValueError):
            Empirical.from_atoms([])