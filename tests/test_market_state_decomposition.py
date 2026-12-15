import unittest
import numpy as np
import pandas as pd
from src.market_state import decompose_boundaries, STRUCTURAL, OCCUPANCY, MULTIPLIERS


class DecompositionTests(unittest.TestCase):
    def test_same_red_shift_different_economics(self):
        idx=pd.date_range("2025-02-03 14:01",periods=4,freq="min",tz="UTC")
        v=np.array([20000.,20012.,20018.,20018.])
        d=np.array([10.,10.,12.,16.])
        x=pd.DataFrame({"reference":v,"sigma":d},index=idx)
        for k,col in zip(MULTIPLIERS,STRUCTURAL):
            x[col]=v+k*d
        for i,col in enumerate(OCCUPANCY):
            x[col]=v+(i-2.5)*d+(i-2.5)**2
        x["occupancy_median"]=v
        a=decompose_boundaries(x)
        np.testing.assert_allclose(a["outward_up"].iloc[1:],12.)
        np.testing.assert_allclose(a["delta_v"].iloc[1:],[12,6,0])
        np.testing.assert_allclose(a["delta_d"].iloc[1:],[0,2,4])
        self.assertEqual(a["both_outward"].iloc[1:].tolist(),[False,False,True])
        self.assertTrue(a["delta_v"].iloc[:1].isna().all())
        self.assertTrue(a["occ_asymmetry_3"].gt(0).all())
        err=[c for c in a if "error" in c]
        np.testing.assert_allclose(a[err].iloc[1:],0.,atol=1e-12)