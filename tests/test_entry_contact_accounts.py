import unittest
import pandas as pd
from scripts.entry_contact import LEVELS
from scripts.entry_contact_accounts import proposals,score


def fixture():
    states=[]
    outcomes=[]
    for i,(kind,o,e) in enumerate([("hold",.4,.7),("reclaim",1.,.1),("hold",.8,.9)]):
        t=i*60000
        for name,_,_ in LEVELS:
            states.append(dict(session="day",origin=t,level=name,state=kind,
                side=1,signal=int(name=="green"),occ=o,eff=e))
        for c in ("quote","stress"):
            outcomes.append(dict(session="day",origin=t,scenario=c,age=5,status="resolved",
                exit=t+300000,long_net=[-3.,4.,5.][i],short_net=[1.,-8.,-7.][i]))
    return pd.DataFrame(states),pd.DataFrame(outcomes)


class ContactAccounts(unittest.TestCase):
    def test_inventory(self):
        e,p=fixture()
        x=proposals(e)
        self.assertEqual(x.joint.tolist(),[0,1,0])
        self.assertEqual(x.occupied.tolist(),[0,1,1])
        a,b=score(x,p)
        self.assertTrue(a.loc[a.policy.eq("pooled"),"blocked"].eq(2).all())
        self.assertTrue(b.loc[b.contrast.eq("joint-pooled"),"delta"].eq(7.).all())
        self.assertTrue(b.loc[b.contrast.eq("joint-pooled"),"directional"].eq(8.).all())
        self.assertTrue(b.loc[b.contrast.eq("joint-pooled"),"drag"].eq(1.).all())
        self.assertTrue(b.loc[b.contrast.eq("red_hold-flat"),"delta"].eq(0.).all())

    def test_unresolved(self):
        e,p=fixture()
        p.loc[p.origin.eq(60000),"status"]="unresolved"
        a,b=score(proposals(e),p)
        self.assertTrue(b.loc[b.contrast.eq("joint-pooled"),"delta"].isna().all())
        self.assertTrue(b.loc[b.contrast.eq("pooled-flat"),"delta"].eq(-3.).all())
        with self.assertRaises(ValueError):
            proposals(e.iloc[1:])
        with self.assertRaises(ValueError):
            score(proposals(e),p.iloc[1:])