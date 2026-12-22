import unittest
from scripts.entry_pullback_accounts import replacement
import pandas as pd
from scripts.entry_contact_accounts import score_family
from scripts.entry_pullback import ARMS, PAIRS


class PullbackAccount(unittest.TestCase):
    def test_replacement(self):
        x=pd.DataFrame(dict(session="s",origin=[0,60000],flat=0,turn=1,
            frozen=[1,0],stepped=[0,1],widen=[0,1],resident=0,joint=0))
        p=pd.concat([pd.DataFrame(dict(session="s",origin=[0,60000],scenario=c,
            age=5,status="resolved",exit=[300000,360000],long_net=[-2.,5.],
            short_net=[0.,-9.])) for c in ["quote","stress"]],ignore_index=True)
        a,b=score_family(x,p,ARMS,PAIRS)
        self.assertEqual((len(a),len(b)),(14,24))
        r=b.loc[b.contrast.eq("stepped-frozen")]
        self.assertTrue(r.delta.eq(7).all() and r.changed.eq(2).all())
        self.assertTrue(r.directional.eq(8).all() and r.drag.eq(1).all())
        z=replacement(x,p)
        self.assertTrue(z.added.eq(5).all() and z.removed.eq(2).all())
        self.assertTrue(z.changed_attempts.eq(2).all() and z.displaced.eq(0).all())
        p.loc[p.origin.eq(60000),"status"]="unresolved"
        self.assertTrue(replacement(x,p).added.isna().all())
        _,b=score_family(x,p,ARMS,PAIRS)
        self.assertTrue(b.loc[b.contrast.eq("stepped-frozen"),"delta"].isna().all())
        self.assertTrue(b.loc[b.contrast.eq("turn-flat"),"delta"].eq(-2).all())