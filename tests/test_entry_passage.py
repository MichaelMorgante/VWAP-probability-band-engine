import unittest
import pandas as pd
from scripts.entry_pairs import paired
from scripts.entry_price_policy import account
from scripts.entry_passage import passage, tape, PRIMARY, evaluate, STRESS


def sample(events,omit=()):
    rows = {i:[100.] for i in range(0,125001,1000) if i not in omit}
    rows.update(events)
    t,b = zip(*[(t,p) for t in sorted(rows) for p in rows[t]])
    return tape(t,b,[x+1 for x in b])


class PassageTest(unittest.TestCase):
    def test_orders(self):
        for side,win,loss in [(1,112.,91.),(-1,88.,109.)]:
            for cause,p in [("stop",loss),("target",win)]:
                data = sample({250:[100.],500:[p],750:[p-2*side]})
                r = passage(data,0,side,"G10",PRIMARY)
                self.assertEqual((r["cause"],r["trigger"],r["exit"]),(cause,500,750))
                self.assertEqual(r["net"],8 if cause=="target" else -13)
                self.assertEqual(list(evaluate(data,[(0,side,"G10")]))[1],
                                 passage(data,0,side,"G10",STRESS))
            x = sample({250:[100.],500:[loss,win]})
            self.assertEqual(passage(x,0,side,"G10",PRIMARY)["reason"],"dual_touch")
            x = sample({250:[100.],120000:[win],120250:[100.]})
            r = passage(x,0,side,"G10",PRIMARY)
            self.assertEqual((r["cause"],r["net"],r["exit"]),("time",-2,120250))
            ref = paired(0,x[1][0][1],x[1][1:],5000,PRIMARY,deadline=120000)
            a = passage(x,0,side,"T2",PRIMARY)
            self.assertEqual(a["net"],ref["long_net" if side==1 else "short_net"])
            self.assertEqual(a["exit"],ref["exit"])

    def test_interruptions(self):
        def check(x):
            return passage(x,0,1,"G10",PRIMARY)
        self.assertEqual(check(sample({},[0]))["status"],"stale")
        self.assertEqual(check(sample({},range(1000,6000,1000)))["status"],"no_fill")
        missing = range(2000,8000,1000)
        self.assertEqual(check(sample({8000:[112.]},missing))["cause"],"unknown")
        self.assertEqual(check(sample({250:[100.],500:[112.]},missing))["exit"],1000)
        z = check(sample({250:[100.],1000:[112.]},missing))
        self.assertEqual((z["cause"],z["status"]),("target","unresolved"))

    def test_inventory(self):
        x = pd.DataFrame(dict(origin=[0,60000,120000],signal=[1,1,-1],
            status=["resolved","unresolved","resolved"],exit=[120000,None,180000],
            long_net=[3,None,-1],short_net=[-3,None,1]))
        a = account(x,"signal")
        self.assertEqual((a["attempts"],a["blocked"],a["points"]),(2,1,4))