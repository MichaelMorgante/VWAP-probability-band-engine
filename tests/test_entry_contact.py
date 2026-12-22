import unittest
import numpy as np
import pandas as pd
from scripts.entry_contact import episodes,support


def sample(s=1):
    t=np.arange(9)*60000
    h=pd.DataFrame(dict(session="fixture",origin=t,centre=100.,width=2.,lag_ms=0.,
                       close=100+s*np.array([3,3,3,3,3,2,1,3,3.])))
    ms=np.arange(0,t[-1]+1000,1000)
    bid=np.full(len(ms),100.+s*3)
    bid[250]=100+1.5*s
    return h,ms,bid


def green(h,t,b):
    return [r for r in episodes(h,t,b) if r["level"]=="green"]


class Contact(unittest.TestCase):
    def test_recovery(self):
        for s in (-1,1):
            h,t,b=sample(s)
            h.loc[5:,"centre"]=100+4*s
            x=green(h,t,b)
            self.assertEqual([a["state"] for a in x[5:8]],["loss","pending","reclaim"])
            r=x[7]
            self.assertEqual((r["side"],r["signal"],r["delay"],r["occ"]),(s,s,2,1.))
            self.assertEqual((r["depth"],r["eff"]),(.25,1.))
            h.loc[7,"lag_ms"]=5001
            self.assertEqual(green(h,t,b)[7]["signal"],0)

    def test_prefix_and_cutoff(self):
        h,t,b=sample()
        h.loc[5,"close"]=103.
        r=green(h,t,b)[5]
        self.assertEqual((r["state"],r["signal"]),("hold",1))
        b[t>=300000]=90.
        h.loc[6:,"close"]=90.
        self.assertEqual(green(h,t,b)[5],r)
        b[250]=103.
        self.assertEqual(green(h,t,b)[5]["state"],"clear")
        b[251]=102.
        self.assertEqual(green(h,t,b)[5]["depth"],0.)

    def test_gap_and_end(self):
        h,t,b=sample()
        keep=(t<300000)|(t>307000)
        self.assertEqual(green(h,t[keep],b[keep])[6]["state"],"interrupted")
        x=pd.DataFrame(episodes(h.iloc[:7],t,b)).assign(session="fixture",run_id="a")
        self.assertEqual(support(x).query("level=='green'").censored.item(),1)

    def test_inward(self):
        h,t,b=sample()
        b[250]=104.5
        h.loc[5,"close"]=103.
        x=episodes(h,t,b)
        r=next(a for a in x if a["origin"]==300000 and a["level"]=="orange")
        self.assertEqual((r["signal"],r["occ"],r["depth"]),(-1,1.,.25))