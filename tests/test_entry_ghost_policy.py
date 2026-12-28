import unittest
import pandas as pd
from scripts.entry_ghost_policy import project


class Policy(unittest.TestCase):
    def test_projection(self):
        for level,d in [("hi1",1),("lo1",-1)]:
            x=pd.DataFrame(dict(session="s",origin=range(6),level=level,
                orientation=["out"]*4+["in"]*2,
                kind=["both","fixed_only","both","excursion","both","updated_only"],
                clean=[True,False,False,False,True,False],fixed=-1.,updated=-1.))
            r=project(x,x)
            self.assertEqual(r.outLag.tolist(),[0,d,0,0,0,0])
            self.assertEqual(r.wideLag.tolist(),[0,0,d,0,0,0])
            self.assertEqual(r.reject.iloc[3],-d)
            self.assertEqual(r.inNow.sum(),-2*d)
            for n in range(1,6):
                pd.testing.assert_frame_equal(project(x[:n],x[:n]),r[:n])

    def test_collision(self):
        x=pd.DataFrame(dict(session="s",origin=1,level=["hi1","lo1"],
            orientation="out",kind="excursion",clean=False,fixed=-1.,updated=-1.))
        r=project(x[:1],x)
        self.assertTrue(r.reject_conflict.item())
        self.assertEqual(r.reject.item(),0)
        x["kind"]="updated_only"
        with self.assertRaises(ValueError):
            project(x[:1],x)