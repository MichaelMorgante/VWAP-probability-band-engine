import unittest
import pandas as pd
from scripts.entry_price_policy import forward, account, contrast


class Policy(unittest.TestCase):
    def test_future_and_fallback(self):
        rows = [dict(session=f"d{i:02}",origin=t,block=0,age=5,scenario=c,
                     lag_ms=10,ready=t==0,eff60=1.,log_rv=1.,status="resolved",
                     direction=4.,drag=1.,long_net=3.,short_net=-5.,exit=t+300001)
                for i in range(23) for c in ("quote","stress") for t in (0,300000,360000)]
        x = pd.DataFrame(rows)
        y,a = forward(x)
        self.assertTrue(a.volatility.eq(1).all())
        self.assertTrue(y.loc[y.policy.eq("motion"),"points"].eq(6).all())
        self.assertEqual(len(contrast(y)),8)
        x.loc[x.session.eq("d22"),["direction","long_net"]] = -1000.
        _,b = forward(x)
        pd.testing.assert_frame_equal(a,b)

    def test_unknown(self):
        x = pd.DataFrame(dict(origin=[0,600000],motion=[1,1],status=["unresolved","resolved"]))
        r = account(x,"motion")
        self.assertEqual((r["attempts"],r["blocked"]),(1,1))
        self.assertTrue(pd.isna(r["points"]))

    def test_native_account(self):
        from scripts.entry_pairs import ledger
        from test_strategy_replay import fixture
        from src.strategy_execution import Book, Rules, Action
        from src.adaptive_executable_risk import SCENARIOS
        _,quotes,_,r = fixture()
        grid = [r.start+i*60000 for i in range(9)]
        signals = {t:1 if i<6 else -1 for i,t in enumerate(grid)}
        pairs = pd.DataFrame(ledger(quotes,grid))
        pairs["motion"] = pairs.origin.map(signals)
        for cost in SCENARIOS:
            b = Book(Rules(grid[0],grid[-1]+300000,cost=cost))
            groups = {}
            for q in quotes:
                groups.setdefault(q.timestamp_ms,[]).append(q)
            for t in sorted(set(groups)|set(grid)):
                b.advance(t,groups.get(t,()))
                if t in signals:
                    b.decide(Action(signals[t]))
            out = account(pairs.loc[(pairs.age==5)&(pairs.scenario==cost.name)],"motion")
            self.assertEqual(out["blocked"],sum(x["status"]=="overlap" for x in b.rows))
            self.assertAlmostEqual(out["points"],b.cash)
            self.assertEqual(out["filled"],2)