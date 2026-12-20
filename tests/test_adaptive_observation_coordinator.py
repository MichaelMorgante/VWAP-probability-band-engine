import unittest
from datetime import date
from math import sin
from src.adaptive_clock import SessionClock,Quote,BidBar
from src.adaptive_coordinator import AdaptiveCoordinator
from src.adaptive_seasonality import SeasonalProfile
from test_adaptive_coordinator import fixture
from test_adaptive_path_release import fixture as path_fixture

class ObservationCoordinatorTests(unittest.TestCase):
    def test_native_path_and_midpoint_maturity(self):
        d=date(2025,7,9); clock=SessionClock(d); t=clock.context_ms
        cal=fixture(d,SeasonalProfile(d,date(2025,7,8),100,"fixture",(1.,)*26,(1.,)*26,(1.,)*20))
        cal.common_path=(path_fixture(),)
        a=AdaptiveCoordinator(cal)
        q=tuple(Quote(t+i*1000,i,100.+.001*i+.1*sin(i/11),
                      100.5+.001*i+.1*sin(i/11)) for i in range(8101))
        bars=[]
        for i in range(0,8100,60):
            p=[v.bid for v in q[i:i+60]]
            bars.append(BidBar(t+i*1000,p[0],max(p),min(p),p[-1],60))
        u=a.advance(t+8100000,quotes=q,bars=bars)
        o=t+7200000
        records=[r for v in u for r in v.resolved]
        path=next(r for r in records if r.key==("bid_path",d,5,o))
        self.assertTrue(path.matched)
        self.assertEqual(path.maturity_ms,t+8100000)
        self.assertEqual(tuple(x.terminal for x in path.label),
                         tuple(q[i-1].bid for i in (7260,7500,8100)))
        mid=next(r for r in records if r.key==("midpoint",d,5,o,30))
        self.assertEqual(mid.label.terminal_price,q[7230].midpoint)
        self.assertAlmostEqual(mid.label.realized_variation,
                               sum((q[i].midpoint-q[i-1].midpoint)**2 for i in range(7201,7231)))
        self.assertEqual(mid.maturity_ms,t+7230000)
        for r in records:
            self.assertLessEqual(r.maturity_ms,t+8100000)

if __name__=="__main__": unittest.main()