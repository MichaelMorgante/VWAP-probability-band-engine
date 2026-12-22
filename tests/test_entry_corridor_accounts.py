import unittest
import pandas as pd
from scripts.entry_corridor_accounts import score


class Accounting(unittest.TestCase):
    def test_replacement(self):
        a=pd.DataFrame(dict(session="d",origin=[0,60000,360000],outward=1,
                           translated=1,relative=[0,1,1],confirmed=0))
        x=pd.DataFrame([dict(session="d",origin=t,age=5,scenario=c,status="resolved",
                       exit=t+300001,long_net=y,short_net=-y-2)
                       for c in ("quote","stress") for t,y in zip(a.origin,[-3,5,1])])
        _,z=score(a,x)
        r=z.loc[z.contrast.eq("relative-outward")].iloc[0]
        self.assertEqual((r.removed,r.added,r.displaced,r.delta),(3,5,-1,7))
        x.loc[x.origin.eq(60000),"status"]="unresolved"
        _,z=score(a,x)
        self.assertTrue(z.loc[z.contrast.eq("relative-outward"),"delta"].isna().all())
        self.assertTrue(z.loc[z.contrast.eq("outward-flat"),"delta"].eq(-2).all())