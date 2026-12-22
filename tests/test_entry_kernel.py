import unittest
import numpy as np
import pandas as pd
from scripts.entry_kernel import ARMS, FEATURES, predict


def fixture():
    rng=np.random.default_rng(79)
    z=pd.DataFrame(rng.normal(size=(252,len(FEATURES))),columns=FEATURES)
    z["session"]=np.repeat(np.arange(21),12)
    z["origin"]=np.arange(len(z))
    z["lag_ms"]=np.arange(len(z))%7
    z["ready"]=z["ghost_window"]=True
    z["status"]="resolved"
    z["drag"]=2.
    z["direction"]=4.
    return z.iloc[:-12].copy(),z.iloc[-12:][FEATURES].copy()


class Kernel(unittest.TestCase):
    def test_known(self):
        p,z=fixture()
        z.iloc[1,z.columns.get_loc("ghost_window")]=False
        z.iloc[2,z.columns.get_loc("ready")]=False
        a=predict(p,z)
        self.assertEqual(a.PSG.tolist(),[1,1,0]+[1]*9)
        self.assertTrue(np.isnan(a.PSG_mu.iloc[1]))
        self.assertTrue(a.P_ess.dropna().between(.999,20.001).all())
        p["direction"]=0.
        self.assertTrue(predict(p,z)[ARMS].eq(0).all().all())

    def test_isolation(self):
        p,z=fixture()
        p["direction"]=p.solid_z*10
        a=predict(p,z)
        z.iloc[-1,z.columns.get_loc("solid_z")]+=10
        b=predict(p,z)
        pd.testing.assert_frame_equal(a.iloc[:-1],b.iloc[:-1])
        np.testing.assert_allclose(a.P_mu,b.P_mu)
        np.testing.assert_allclose(a.PG_mu,b.PG_mu)
        with self.assertRaises(ValueError):
            predict(p,z.assign(direction=0))
        with self.assertRaises(ValueError):
            predict(p,z.assign(session=19))