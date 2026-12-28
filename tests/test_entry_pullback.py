import unittest
import numpy as np
import pandas as pd
from scripts.entry_pullback import classify


def case(d=1,shift=0.,width=.25):
    t=np.arange(7)*60000
    v=np.r_[np.full(5,100.),100+d*shift,100+d*shift]
    w=np.r_[np.full(5,2.),2+width,2+width]
    h=pd.DataFrame(dict(session="day",origin=t,centre=v,width=w,lag_ms=0.,
        close=100+d*np.array([3,3,3,3,3,2.5,3]),translation=np.diff(v,prepend=v[0]),
        expansion=np.diff(w,prepend=w[0])))
    ms=np.arange(0,361000,1000)
    return h,ms,np.full(len(ms),100+d*2.75)


class Pullback(unittest.TestCase):
    def test_mirror_and_cutoff(self):
        for d in [-1,1]:
            h,t,p=case(d)
            r=classify(h,t,p)[-1]
            self.assertEqual((r["route"],r["joint"],r["occ"]),("both",d,1.))
            p[-1]=100
            h.loc[6,["width","expansion"]]=[5.,2.75]
            self.assertEqual(classify(h,t,p)[-1],r)

    def test_repricing(self):
        for d in [-1,1]:
            h,t,p=case(d,shift=.25)
            self.assertEqual(classify(h,t,p)[-1]["route"],"fixed_only")
            h,t,p=case(d,shift=-.5)
            p[300]=100+d*2
            self.assertEqual(classify(h,t,p)[-1]["route"],"step_only")
            p[299]=100+d*2
            self.assertEqual(classify(h,t,p)[-1]["route"],"neither")

    def test_exclusions(self):
        h,t,p=case()
        keep=(t<260000)|(t>270000)
        self.assertEqual(classify(h,t[keep],p[keep])[-1]["reason"],"gap")
        h.loc[6,"lag_ms"]=5001
        self.assertEqual(classify(h,t,p)[-1]["reason"],"stale")
        h.loc[6,"close"]=102.5
        self.assertEqual(classify(h,t,p)[-1]["reason"],"no_turn")
        h.loc[5,"translation"]=1.
        with self.assertRaises(ValueError):
            classify(h,t,p)

    def test_separate_filters(self):
        h,t,p=case(width=0.)
        self.assertEqual(classify(h,t,p)[-1]["resident"],1)
        self.assertEqual(classify(h,t,p)[-1]["widen"],0)
        h,t,p=case()
        h.loc[:2,"close"]=101.
        r=classify(h,t,p)[-1]
        self.assertEqual((r["widen"],r["resident"],r["joint"]),(1,0,0))