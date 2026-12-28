import unittest
from datetime import date
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import historical_geometry as hg


class HistoricalGeometryTest(unittest.TestCase):
    def test_causal_grid_and_bounds(self):
        d = "2022-03-15"
        start = hg.SessionClock(date.fromisoformat(d)).context_ms
        t = np.arange(0, 450*60000, 1000, dtype=np.int64)
        t = t[(t < 1001000) | (t >= 1010000)]
        t = np.sort(np.r_[t, 7200000])
        ms = start+t
        bid = 100+np.sin(np.arange(len(ms))*.013)
        ask = bid+.6

        def bars(p):
            edges = np.searchsorted(t,np.arange(450)*60000)
            return np.array([[p[i],p[i:j].max(),p[i:j].min(),p[j-1],j-i]
                             for i,j in zip(edges,edges[1:])])

        b = bars(bid)
        s,l,_ = hg.replay(d,b,ms,bid,ask)
        self.assertEqual(l.width.first_valid_index(),120)
        self.assertTrue(pd.isna(l.width.iloc[1010000//5000]))
        self.assertEqual(l.seq.iloc[1440],np.searchsorted(t,7200000,side="right")-1)
        self.assertEqual(l.mid_bound.max(),0)
        self.assertEqual(l.width_bound.max(),0)
        future = bid.copy()
        future[t>7200000] += 4
        s1,l1,_ = hg.replay(d,bars(future),ms,future,future+.6)
        pd.testing.assert_frame_equal(s.iloc[:120,:5],s1.iloc[:120,:5])
        pd.testing.assert_frame_equal(l.iloc[:1441,:9],l1.iloc[:1441,:9])
        # Synthetic single-row uncertainty with unchanged segment history.
        j = int(np.searchsorted(t,7240000))
        b[120,4] -= 1
        _,u,_ = hg.replay(d,b,ms,bid,ask)
        keep = np.arange(len(t)) != j
        _,v,_ = hg.replay(d,b,ms[keep],bid[keep],ask[keep])
        self.assertGreater(u.mid_bound.max(),0)
        for col in ("centre","width"):
            err = (u[col]-v[col]).abs()
            self.assertTrue((err.dropna() <= u.loc[err.notna(),col+"_bound"]+1e-11).all())

    def test_prefix(self):
        dates = pd.bdate_range("2022-01-03",periods=24).strftime("%Y-%m-%d")
        x = pd.DataFrame(1.,index=dates,columns=hg.COLUMNS)
        x.iloc[20,:] = 22.
        x.iloc[:21,0] = np.nan
        with TemporaryDirectory() as tmp:
            log,path = hg.release(x,Path(tmp).resolve())
            self.assertEqual(log.issued.tolist(),[0]*22+[1,1])
            self.assertEqual(log.min_support.iloc[22],1)
            self.assertEqual(path,hg.release(x,Path(tmp).resolve())[1])
        x.iloc[:,0] = 1.
        r,_ = hg.earlier(x)
        self.assertEqual(r.session.iloc[0],dates[20])
        self.assertEqual(r.iloc[0,4],1.)
        self.assertEqual(r.iloc[1,4],2.)


if __name__ == "__main__":
    unittest.main()
