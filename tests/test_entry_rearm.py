import unittest
import numpy as np
import pandas as pd
from scripts.entry_rearm import extract,reconcile,candle,timing


def sample(d):
    p=100+d*np.array([3,3,3,3,3,-3,-2.5,3,3.])
    h=pd.DataFrame(dict(session="x",origin=np.arange(len(p))*60000,close=p,
                       centre=100.,width=2.,lag_ms=0.))
    t=np.arange(0,481000,1000)
    b=p[np.minimum(t//60000+1,len(p)-1)].copy()
    b[310]=100-d
    return h,t,b


class Rearm(unittest.TestCase):
    def test_sides(self):
        for d in [-1,1]:
            h,t,b=sample(d)
            r=extract(h,t,b)
            reconcile(pd.DataFrame(r))
            self.assertEqual((r[6]["extra"],r[6]["other"],r[6]["parallel"]),(1,1,1))
            self.assertEqual((r[5]["result"],r[6]["result"]),("reclaim","hold"))
            s=extract(h.iloc[:7],t,b)
            self.assertEqual(s[5]["result"],"censored")
            for k in ("raw","shared","split","source_colour","source_wick"):
                self.assertEqual(s[5][k],r[5][k])
            self.assertEqual(s[6],r[6])

    def test_gap(self):
        h,t,b=sample(1)
        keep=(t<300000)|(t>307000)
        r=extract(h,t[keep],b[keep])
        reconcile(pd.DataFrame(r))
        self.assertEqual(r[5]["result"],"interrupted")

    def test_morphology(self):
        for d in [-1,1]:
            for path,kind,wick,cross in [([1,0,2],"aligned",1,0),
                    ([2,-1,1],"adverse",1,0),([-1,1],"aligned",0,1),
                    ([1,1],"doji",0,0)]:
                x=candle(100+d*np.array(path),d,100.,2.)
                self.assertEqual((x["colour"],x["wick"],x["cross"]),(kind,wick,cross))
            self.assertIsNone(candle([100,100],d,100.,2.)["location"])

    def test_order(self):
        x=timing(np.array([0,1,1,3,7]),np.array([3,2,3,1,3]),1,2)
        self.assertEqual((x["touch_ms"],x["breach_ms"],x["returns"]),(0,4,2))
        h,t,b=sample(1)
        b[360]=90.
        self.assertEqual(extract(h,t,b)[6]["source_wick"],1)