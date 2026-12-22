import unittest
import pandas as pd
import numpy as np
from scripts.entry_corridor import classify
from scripts.entry_influence import influence


def sample(d=1):
    h=pd.DataFrame(dict(session="fixture",origin=[0,60000],close=[100+d,100+2*d],
        centre=[100,100+.5*d],width=[4,5],price_move=[0,d],translation=[0,.5*d],
        expansion=[0,1],ghost_window=True,ghost_occ=d*.5))
    ms=np.arange(0,61000,1000)
    return h,ms,np.full(len(ms),100+2*d,dtype=float)


class Corridor(unittest.TestCase):
    def test_path(self):
        for d in (1,-1):
            h,t,p=sample(d)
            r=classify(h,t,p)[1]
            self.assertEqual((r["lane"],r["outward"],r["translated"],r["relative"]),(0,d,d,0))
            p[-1]=200
            self.assertEqual(classify(h,t,p)[1],r)
            p[7]=100+4*d
            self.assertEqual(classify(h,t,p)[1]["reason"],"touch_or_cross")
            self.assertEqual(classify(h,t[7:],p[7:])[1]["reason"],"gap")

    def test_confirmation(self):
        h,t,p=sample()
        h.loc[1,["width","expansion"]]=[4,0]
        self.assertEqual(classify(h,t,p)[1]["confirmed"],1)
        h.loc[1,"ghost_occ"]=0.
        self.assertEqual(classify(h,t,p)[1]["confirmed"],0)
        h.loc[1,"ghost_window"]=False
        self.assertEqual(classify(h,t,p)[1]["outward"],0)

    def test_influence(self):
        a=pd.DataFrame(dict(session=list("abcd"),scenario="stress",mode="full",
                            contrast="test",delta=[9.,-2.,-2.,np.nan]))
        x=influence(a).iloc[0]
        self.assertEqual((x.driver,x.sign_changes,x.without_driver),("a",1,-2.))