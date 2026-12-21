from dataclasses import replace
import unittest
from scripts.entry_geometry import extract
from src.strategy_replay import simulate,controls
from test_strategy_replay import fixture


class Geometry(unittest.TestCase):
    def test_against_coordinator(self):
        c,q,b,r=fixture()
        times=[r.start,r.start+60000]
        rows=extract(c,q,b,times)
        _,geo,_,_=simulate(c,q,b,r,controls())
        for row in rows:
            a,g=[next(p for p in geo if p["model"]==name and p["t"]==row["origin"])
                 for name in ("RMS15","m60_H60_5s")]
            self.assertEqual(row["centre"],a["centre"])
            self.assertEqual(row["solid_z"],(a["price"]-a["centre"])/row["width"])
            self.assertTrue(row["ghost_window"])
            self.assertEqual(row["route"],g["status"])
            self.assertEqual(row["ghost_centre"],g["centre"])
            self.assertEqual(row["ghost_mid"],g["price"])
        changed=tuple(replace(x,bid=x.bid+20,ask=x.ask+20)
                      if x.timestamp_ms>r.start else x for x in q)
        self.assertEqual(rows[0],extract(c,changed,b,times)[0])
        gap=[x for x in q if not r.start-20000<x.timestamp_ms<r.start-5000]
        self.assertFalse(extract(c,gap,b,times)[0]["ghost_window"])

    def test_rank(self):
        import pandas as pd
        from scripts.entry_geometry import PRICE,SOLID,GHOST,diagnostics
        x=pd.DataFrame({k:[1.,2.,3.] for k in PRICE+SOLID+GHOST})
        x=x.assign(session="example",ready=True,ghost_window=[False,False,False])
        d=diagnostics(x)
        self.assertEqual(d.loc[d.n.gt(0),"rank"].tolist(),[1,1])
        self.assertEqual(d.loc[d.population.eq("common"),"n"].sum(),0)