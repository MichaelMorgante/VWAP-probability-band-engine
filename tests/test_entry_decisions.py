import unittest
import pandas as pd
from scripts.entry_decisions import decisions,exposure


class Decisions(unittest.TestCase):
    def test_prefix_and_sides(self):
        e=pd.DataFrame(dict(session=["a"]*3+["b"]*2,origin=[1,2,3,1,2],raw=[1,-1,1,-1,1],
            source_colour=["aligned","adverse","doji","aligned","adverse"],
            shared=1,split=1,source_wick=1,result="hold",valid_close=1,fresh_end=1))
        e["finish"]=e.origin
        x=decisions(e,e)
        self.assertEqual(x.lag.tolist(),[0,0,1,0,0])
        self.assertEqual(x.aligned.tolist(),[1,0,0,-1,0])
        for n in range(1,6):
            pd.testing.assert_frame_equal(decisions(e.iloc[:n],e.iloc[:n]),x.iloc[:n])

    def test_resolution(self):
        x=pd.DataFrame(dict(session="a",origin=[1,2,3]))
        e=pd.DataFrame([dict(session="a",origin=1,finish=3,raw=-1,valid_close=1,
            fresh_end=1,shared=0,split=1,source_wick=0,source_colour="adverse",result="reclaim")])
        a=decisions(x,e)
        self.assertEqual(a.splitA.tolist(),[0,0,-1])
        self.assertEqual(a.oldA.sum(),0)
        with self.assertRaises(ValueError):
            decisions(x,pd.concat([e,e]))

    def test_exposure(self):
        x=pd.DataFrame(dict(session="a",origin=[0,60000],wick=1,aligned=1,adverse=0,lag=0))
        p=pd.concat([pd.DataFrame(dict(session="a",scenario=c,origin=x.origin,age=5,
            status="resolved",entry=[250,60250],exit=[300250,360250],
            long_net=1.,short_net=-2.)) for c in ["stress","quote"]])
        self.assertEqual(exposure(x,p).held_s.sum(),1200)
        p.loc[p.origin.eq(0),"status"]="unresolved"
        self.assertEqual(exposure(x,p).held_s.isna().sum(),4)