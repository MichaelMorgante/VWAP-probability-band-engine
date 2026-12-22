import unittest
import numpy as np
import pandas as pd
from scripts.entry_kernel_accounts import evaluate,differences,inference


class Accounts(unittest.TestCase):
    def test_paths(self):
        a=pd.DataFrame([dict(session="d",origin=t,P=1,PS=1,PG=1,PSG=1,joint=t>0)
                        for t in (0,60000,300000,360000)])
        x=pd.DataFrame([dict(session="d",origin=t,scenario=c,age=5,status="resolved",
                             exit=t+300001,long_net=3.,short_net=-5.)
                        for c in ("stress","quote") for t in a.origin])
        d=evaluate(a,x)
        self.assertTrue(d.loc[d["mode"]=="full","points"].eq(6).all())
        self.assertTrue(d.loc[d["mode"]=="matched","points"].eq(3).all())
        dd=differences(d)
        self.assertTrue(dd.loc[dd.contrast=="Gamma","delta"].eq(0).all())
        d.loc[d.policy=="PS","points"]=np.nan
        dd=differences(d)
        self.assertTrue(dd.loc[dd.contrast=="Gamma","delta"].isna().all())
        self.assertTrue(dd.loc[dd.contrast=="PSG-P","delta"].eq(0).all())

    def test_blocks(self):
        x=pd.DataFrame(dict(session=range(50),scenario="stress",mode="full",
                            contrast="PSG-P",delta=np.arange(50,dtype=float)))
        x.loc[0,"delta"]=np.nan
        a=inference(x,reps=100)
        pd.testing.assert_frame_equal(a,inference(x,reps=100))
        self.assertEqual(a.missing.iloc[0],1)
        self.assertLess(a.lower_complete.iloc[0],25)