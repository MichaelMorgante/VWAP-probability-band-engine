import unittest
import pandas as pd
import numpy as np
from scripts.entry_cross_clock import attach,decide,CONTROLS


class CrossClock(unittest.TestCase):
    def test_step(self):
        for d in [-1,1]:
            s=pd.DataFrame(dict(session="s",origin=[0,60000],centre=[100.,102.],width=2.))
            q=pd.DataFrame(dict(session="s",origin=[55000,60000,65000],mid=101.,inNow=d,
                prior_full=True,occupation=[.5,.75,.25]))
            z=decide(attach(q,s))
            self.assertEqual(z.toward.tolist(),[-1,1,1])
            self.assertEqual(z.age.tolist(),[55000,0,5000])
            self.assertEqual(z.reside.tolist(),[0,d,0])
            s.loc[1,"centre"]=50.
            self.assertEqual(attach(q,s).gap.iloc[0],z.gap.iloc[0])
            with self.assertRaises(ValueError):
                attach(q,s.iloc[:1])

    def test_prefix(self):
        x=pd.DataFrame(dict(session=["a","a","b","b"],origin=[1,2,1,2],
            inNow=[-1,1,-1,1],gap=[1.,0.,-1.,2.],prior_full=[False,True,True,True],
            occupation=[np.nan,.5,.8,1.]))
        z=decide(x)
        self.assertEqual(z.lagJ.tolist(),[0,0,-1,0])
        self.assertEqual(z.toward.tolist(),[-1,1,1,1])
        for k,lag in CONTROLS:
            self.assertEqual(z[lag].iloc[2],z[k].iloc[0])
        for n in range(1,5):
            pd.testing.assert_frame_equal(decide(x[:n]),z[:n])