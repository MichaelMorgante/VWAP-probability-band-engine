import unittest
import numpy as np
import pandas as pd
from scripts.build_native_empirical_atoms import timeline,reach_atoms


class NativeAtomBuilderTests(unittest.TestCase):
    def test_longest_support_and_inclusive_endpoint(self):
        start=7200000
        t=start+np.arange(301,dtype=np.int64)*1000
        price=np.full(len(t),100.)
        price[60]=102.
        price[300]=97.
        pub=np.array([start],dtype=np.int64)
        v=np.array([[100.,1.,94.,96.,98.,102.,104.,106.]])
        tl=timeline(t,price,pub,v,5)
        j=np.searchsorted(tl["time"],start,side="right")-1
        f=pd.DataFrame([dict(origin_ms=start,timeline_ix=j,quote_ix=0,
                            price=100.,scale=2.,ready=True)])
        a=reach_atoms(t,price,tl,f,"Local Gaussian")
        np.testing.assert_array_equal(a[60],[[0.,1.,1.]])
        np.testing.assert_array_equal(a[300],[[-1.5,1.,-1.5]])
        mask=(t<start+100000)|(t>start+110000)
        cut=timeline(t[mask],price[mask],pub,v,5)
        a=reach_atoms(t[mask],price[mask],cut,f,"Local Gaussian")
        self.assertEqual(a[60].shape,(0,3))
        self.assertEqual(a[300].shape,(0,3))