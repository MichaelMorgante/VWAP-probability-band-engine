import unittest
import numpy as np
import pandas as pd
from scripts.entry_ghost_events import transitions,summarise,LEVELS


def sample(d=1,price=3,boundary=2,peak=3):
    p=100+d*np.array([1.]*12+[price])
    x=pd.DataFrame(dict(origin=np.arange(13)*5000,session="d",ready=True,segment=1,
        route="test",release="r",mid=p,width=2.,centre=100.,high=p,low=p,spread=1.,
        updates=1,in_sample=np.arange(13)==12))
    for key,m in zip(LEVELS,[-6,-4,-2,2,4,6]):
        x[key]=100.+m
    name="hi1" if d==1 else "lo1"
    x.loc[12,"width"]=boundary
    for key,m in zip(LEVELS,[-3,-2,-1,1,2,3]):
        x.loc[12,key]=100.+m*boundary
    x.loc[12,"high" if d==1 else "low"]=100.+d*peak
    return x,name


class Events(unittest.TestCase):
    def test_routes(self):
        for d in [-1,1]:
            for price,b,peak,k in [(3,2,3,"both"),(3,4,3,"fixed_only"),
                (1,.5,1,"updated_only"),(1,2,2,"excursion"),(1,2,1,"clear")]:
                x,name=sample(d,price,b,peak)
                a=transitions(x).set_index("level").loc[name]
                self.assertEqual((a.kind,a.orientation,a.persistent),(k,"out",True))
                self.assertEqual(a.clean,k=="both")

    def test_gap_and_clusters(self):
        x,_=sample(price=7,peak=7)
        _,r=summarise(x)
        self.assertEqual((r.iloc[0].levels,r.iloc[0].multiple),(3,1))
        x.loc[12,"segment"]=2
        self.assertTrue(transitions(x).empty)

    def test_inward_and_tie(self):
        x,k=sample()
        x.loc[11,["mid","high","low"]]=103.
        x.loc[12,["mid","low","high"]]=102.
        a=transitions(x).set_index("level").loc[k]
        self.assertEqual((a.orientation,a.kind,a.fixed_equal),("in","excursion",True))
        x.loc[11,"mid"]=102.
        self.assertFalse(transitions(x).level.eq(k).any())